"""
Offline PDF RAG chatbot (Gradio UI).

A fully local Retrieval-Augmented Generation app:
  - LLM:        GPT4All (runs on your machine, no API key)
  - Embeddings: sentence-transformers/all-MiniLM-L6-v2 (local copy)
  - Vector DB:  Chroma (persistent, on disk)
  - Optional:   a lightweight "Graph RAG" layer that links chunks by
                co-mentioned entities (spaCy + networkx) and fuses those
                results with vector search.

Everything runs offline once the model and embeddings are downloaded.

Run:
    python app.py
Then open the printed local URL (default http://127.0.0.1:7864).
"""

import os
import re
import json
import shutil
import pickle
from pathlib import Path
from typing import List, Tuple, Dict, Any
from collections import defaultdict

import gradio as gr
from pypdf import PdfReader
import chromadb
from chromadb.utils import embedding_functions
from gpt4all import GPT4All

# ========== Config (override via environment variables) ==========
# Path to a local GPT4All model file (.gguf). Download one from the GPT4All
# app or https://gpt4all.io and point MODEL_PATH at it.
MODEL_PATH = Path(
    os.getenv(
        "GPT4ALL_MODEL_PATH",
        os.path.expanduser(
            "~/Library/Application Support/nomic.ai/GPT4All/"
            "Meta-Llama-3-8B-Instruct.Q4_0.gguf"
        ),
    )
)
MODEL_DIR = str(MODEL_PATH.parent)
MODEL_NAME = MODEL_PATH.name

DATA_DIR = Path(os.getenv("DATA_DIR", "../sample_docs")).resolve()
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_store")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "local_docs")
LOCAL_MINILM_DIR = Path(
    os.getenv("MINILM_DIR", "./models/all-MiniLM-L6-v2")
).resolve()

CHUNK_CHARS = int(os.getenv("CHUNK_CHARS", "1200"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
TOP_K = int(os.getenv("TOP_K", "4"))

# Graph RAG (optional)
GRAPH_RAG = os.getenv("GRAPH_RAG", "1") == "1"
GRAPH_PATH = Path(os.getenv("GRAPH_PATH", "./graph_store")).resolve()
GRAPH_HOPS = int(os.getenv("GRAPH_HOPS", "1"))        # 0..2 typical
GRAPH_TOP_ENTS = int(os.getenv("GRAPH_TOP_ENTS", "8"))
GRAPH_TOP_CHUNKS = int(os.getenv("GRAPH_TOP_CHUNKS", "20"))

# Keep sentence-transformers fully offline after the first download.
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
# =================================================================

DEVICE = os.getenv("GPT4ALL_DEVICE", "cpu")  # "cpu", "gpu", or a specific gpu

# --- GPT4All (local LLM) ---
gpt = GPT4All(
    model_name=MODEL_NAME,
    model_path=MODEL_DIR,
    allow_download=False,
    device=DEVICE,
    verbose=False,
)

# --- Embeddings: prefer a local MiniLM copy; fall back to lexical retrieval ---
use_tfidf_fallback = False
emb_fn = None
try:
    if not LOCAL_MINILM_DIR.is_dir():
        raise FileNotFoundError(f"Local MiniLM directory not found: {LOCAL_MINILM_DIR}")
    needed = {"config.json", "tokenizer.json"}
    present = {p.name for p in LOCAL_MINILM_DIR.iterdir()}
    if not needed.issubset(present):
        raise FileNotFoundError(f"MiniLM folder missing files {needed} in {LOCAL_MINILM_DIR}")
    emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=str(LOCAL_MINILM_DIR)
    )
except Exception as e:
    print(f"[WARN] Local MiniLM not available ({e}). Falling back to lexical retrieval.")
    use_tfidf_fallback = True
    emb_fn = None

chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)


def init_collection_or_recreate(client, name, embedding_fn):
    """Open the collection with the desired embedder.

    If the stored collection was created with a different embedding function,
    Chroma raises a conflict; in that case recreate it and signal a reindex.
    """
    try:
        col = client.get_or_create_collection(name=name, embedding_function=embedding_fn)
        return col, False
    except ValueError as e:
        msg = str(e).lower()
        if "embedding function" in msg and "conflict" in msg:
            client.delete_collection(name)
            col = client.create_collection(name=name, embedding_function=embedding_fn)
            return col, True
        raise


# ---------- PDF loading & chunking ----------
def load_pdf_text(path: Path) -> str:
    reader = PdfReader(str(path))
    parts = []
    for page in reader.pages:
        try:
            parts.append(page.extract_text() or "")
        except Exception:
            parts.append("")
    return "\n".join(parts)


def chunk_text(text: str, max_chars: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> List[str]:
    text = " ".join((text or "").split())
    if not text:
        return []
    step = max(max_chars - overlap, 1)
    return [text[i:i + max_chars] for i in range(0, len(text), step)]


# ---------- Graph RAG helpers ----------
_SPACY_OK = False
try:
    import spacy
    _nlp = spacy.load("en_core_web_sm")
    _SPACY_OK = True
except Exception:
    _nlp = None

try:
    import networkx as nx
except Exception:
    nx = None


def _normalize_entity(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def _extract_entities(text: str) -> List[str]:
    """Extract candidate entities via spaCy NER/noun-chunks, or a regex fallback."""
    ents = set()
    if _SPACY_OK and _nlp is not None:
        doc = _nlp(text or "")
        for e in doc.ents:
            t = _normalize_entity(e.text)
            if len(t) >= 2:
                ents.add(t)
        for nc in getattr(doc, "noun_chunks", []):
            t = _normalize_entity(nc.text)
            if len(t) >= 2:
                ents.add(t)
    else:
        for tok in re.findall(r"[A-Za-z0-9][A-Za-z0-9\-_/]{2,}", text or ""):
            ents.add(_normalize_entity(tok))
    return list(ents)


def _graph_paths():
    GRAPH_PATH.mkdir(parents=True, exist_ok=True)
    return GRAPH_PATH / "graph.pkl", GRAPH_PATH / "entity_to_chunks.json"


def _save_graph(graph, e2c):
    gpkl, e2c_json = _graph_paths()
    with open(gpkl, "wb") as f:
        pickle.dump(graph, f)
    with open(e2c_json, "w", encoding="utf-8") as f:
        json.dump(e2c, f)


def _load_graph():
    gpkl, e2c_json = _graph_paths()
    if not (gpkl.exists() and e2c_json.exists()):
        return None, None
    with open(gpkl, "rb") as f:
        graph = pickle.load(f)
    with open(e2c_json, "r", encoding="utf-8") as f:
        e2c = json.load(f)
    return graph, e2c


def build_graph_from_collection(col) -> None:
    """Build an entity co-mention graph over all indexed chunks."""
    if not GRAPH_RAG:
        return
    if nx is None:
        print("[GraphRAG] networkx not installed; skipping graph build.")
        return
    print("[GraphRAG] Building graph ...")
    all_docs = col.get()
    ids = all_docs.get("ids", []) or []
    texts = all_docs.get("documents", []) or []

    graph = nx.Graph()
    e2c = defaultdict(list)
    for cid, txt in zip(ids, texts):
        ents = sorted(_extract_entities(txt))
        for e in ents:
            if not graph.has_node(e):
                graph.add_node(e, type="entity")
            e2c[e].append(cid)
        for i in range(len(ents)):
            for j in range(i + 1, len(ents)):
                a, b = ents[i], ents[j]
                if graph.has_edge(a, b):
                    graph[a][b]["weight"] += 1
                else:
                    graph.add_edge(a, b, weight=1, relation="co_mentioned")

    e2c = {k: list(set(v)) for k, v in e2c.items()}
    _save_graph(graph, e2c)
    print(f"[GraphRAG] Done: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges.")


# ---------- Indexing ----------
def _reset_collection():
    try:
        chroma_client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    if use_tfidf_fallback:
        return chroma_client.get_or_create_collection(name=COLLECTION_NAME)
    return chroma_client.get_or_create_collection(name=COLLECTION_NAME, embedding_function=emb_fn)


def index_pdfs() -> str:
    """(Re)build the vector store (and graph) from every PDF in DATA_DIR."""
    global collection
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    pdf_paths = list(DATA_DIR.glob("*.pdf"))
    if not pdf_paths:
        return f"No PDFs found in {DATA_DIR} (upload or place PDFs there)."

    docs = []
    for pdf_path in pdf_paths:
        try:
            raw = load_pdf_text(pdf_path)
            for j, chunk in enumerate(chunk_text(raw)):
                docs.append({
                    "id": f"{pdf_path.name}#{j}",
                    "text": chunk,
                    "source": pdf_path.name,
                })
        except Exception as e:
            print(f"[WARN] Failed to read {pdf_path}: {e}")

    if not docs:
        return "Found PDFs but extracted no text."

    fresh = _reset_collection()
    fresh.add(
        ids=[d["id"] for d in docs],
        documents=[d["text"] for d in docs],
        metadatas=[{"source": d["source"]} for d in docs],
    )
    collection = fresh

    if GRAPH_RAG:
        try:
            build_graph_from_collection(collection)
        except Exception as e:
            print(f"[WARN] Graph build failed: {e}")

    n_files = len({d["source"] for d in docs})
    return f"Indexed {len(docs)} chunks from {n_files} file(s)."


# Open (or recreate) the collection now that indexing is defined.
collection, need_reindex = init_collection_or_recreate(chroma_client, COLLECTION_NAME, emb_fn)
if need_reindex:
    print("[INFO] Embedder changed; reindexing PDFs...")
    print(index_pdfs())


# ---------- Retrieval ----------
def _lexical_score(text: str, query: str) -> float:
    t, q = (text or "").lower(), (query or "").lower()
    return t.count(q) * 10 + min(len(t), 1500) / 1500.0


def _tfidf_rank(all_docs: Dict[str, Any], query: str, k: int) -> List[Dict[str, str]]:
    scored = []
    for i, text in enumerate(all_docs.get("documents", []) or []):
        meta = (all_docs.get("metadatas", []) or [{}])[i] or {}
        cid = (all_docs.get("ids", []) or [None])[i]
        scored.append((_lexical_score(text, query), {
            "id": cid, "text": text, "source": meta.get("source", "unknown"),
        }))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [x[1] for x in scored[:k]]


def chroma_retrieve(query: str, k: int = TOP_K) -> List[Dict[str, str]]:
    if use_tfidf_fallback:
        all_docs = collection.get(include=["documents", "metadatas"])
        return _tfidf_rank(all_docs, query, k)
    res = collection.query(query_texts=[query], n_results=k)
    out = []
    if res and res.get("ids") and res["ids"][0]:
        for i in range(len(res["ids"][0])):
            out.append({
                "id": res["ids"][0][i],
                "text": res["documents"][0][i],
                "source": res["metadatas"][0][i].get("source", "unknown"),
            })
    return out


def _get_chunks_by_ids(col, ids: List[str]) -> List[Dict[str, str]]:
    if not ids:
        return []
    res = col.get(ids=list(ids))
    out = []
    for i, cid in enumerate(res.get("ids", []) or []):
        meta = (res.get("metadatas", []) or [{}])[i] or {}
        out.append({
            "id": cid,
            "text": (res.get("documents", []) or [""])[i],
            "source": meta.get("source", "unknown"),
        })
    return out


def _rerank_basic(chunks: List[Dict[str, str]], query: str, k: int) -> List[Dict[str, str]]:
    scored = [(_lexical_score(c["text"], query), i) for i, c in enumerate(chunks)]
    scored.sort(reverse=True)
    return [chunks[i] for _, i in scored[:k]]


def graph_retrieve(query: str, k_chunks: int = TOP_K) -> List[Dict[str, str]]:
    """Find chunks reachable from the query's entities in the co-mention graph."""
    if not GRAPH_RAG:
        return []
    graph, e2c = _load_graph()
    if graph is None or e2c is None:
        return []

    q_ents = _extract_entities(query)
    if not q_ents:
        return []

    deg = {e: graph.degree(e) for e in q_ents if e in graph}
    focus = [e for e, _ in sorted(deg.items(), key=lambda x: x[1], reverse=True)][:GRAPH_TOP_ENTS]
    if not focus:
        return []

    visited, frontier = set(focus), set(focus)
    for _ in range(max(0, GRAPH_HOPS)):
        nxt = set()
        for node in frontier:
            for nbr in graph.neighbors(node):
                if nbr not in visited:
                    visited.add(nbr)
                    nxt.add(nbr)
        frontier = nxt
        if not frontier:
            break

    cand_ids = set()
    for ent in visited:
        for cid in e2c.get(ent, []):
            cand_ids.add(cid)
            if len(cand_ids) >= GRAPH_TOP_CHUNKS:
                break
        if len(cand_ids) >= GRAPH_TOP_CHUNKS:
            break

    cands = _get_chunks_by_ids(collection, list(cand_ids))
    return _rerank_basic(cands, query, k_chunks)


def fused_retrieve(query: str, k: int = TOP_K) -> List[Dict[str, str]]:
    """Merge vector-search and graph-search hits, de-duplicated, then rerank."""
    base = chroma_retrieve(query, k=k) or []
    graph = graph_retrieve(query, k_chunks=max(k * 2, 8)) if GRAPH_RAG else []
    merged = {}
    for c in base + graph:
        if c and c.get("id"):
            merged[c["id"]] = c
    merged_list = list(merged.values())
    return _rerank_basic(merged_list, query, k) if merged_list else []


# ---------- Synthesis ----------
def synthesize_answer(query: str, chunks: List[Dict[str, str]]) -> str:
    context = "\n\n---\n\n".join(
        f"[{c['source']} | {c['id']}]\n{c['text'][:1500]}" for c in chunks
    )
    prompt = f"""You are a careful assistant. Use ONLY the given CONTEXT.
If the answer is not in the context, say: "I don't know from the provided documents."
Cite sources inline like [source.pdf#chunk].

CONTEXT:
{context}

USER QUESTION: {query}

FINAL ANSWER (with inline [source] citations):"""
    with gpt.chat_session():
        resp = gpt.generate(prompt, temp=0.2, max_tokens=700)
    return (resp or "").strip()


def suggest_followups(user_question: str, assistant_answer: str, n: int = 3) -> List[str]:
    prompt = f"""You are helping a user explore a topic deeper.
Given the USER QUESTION and the ASSISTANT ANSWER, propose {n} concise, helpful follow-up questions the user might ask next.
Rules:
- Keep each question on a single line.
- No numbering or extra text, just the questions.
- Make them diverse (clarification, deeper dive, application).

USER QUESTION:
{user_question}

ASSISTANT ANSWER:
{assistant_answer}

Return exactly {n} lines:
"""
    with gpt.chat_session():
        raw = gpt.generate(prompt, temp=0.5, max_tokens=200)
    lines = [l.strip("- •\t ").rstrip("?") + "?" for l in (raw or "").splitlines() if l.strip()]
    out, seen = [], set()
    for q in lines:
        if q not in seen:
            out.append(q)
            seen.add(q)
        if len(out) == n:
            break
    while len(out) < n:
        out.append("Can you expand on the key assumptions?")
    return out[:n]


# ---------- Gradio UI ----------
def respond(user_msg: str, chat_history: list) -> Tuple[str, list, str, str, str, list]:
    chunks = fused_retrieve(user_msg, k=TOP_K)
    if not chunks:
        assistant_msg = ("I couldn't find relevant passages in your local docs. "
                         "Try reindexing or refining your question.")
        follows = ["What sources are available?",
                   "Can you reindex the PDFs?",
                   "How should I rephrase my query?"]
    else:
        assistant_msg = synthesize_answer(user_msg, chunks)
        follows = suggest_followups(user_msg, assistant_msg, n=3)

    new_hist = (chat_history or []) + [[user_msg, assistant_msg]]
    return "", new_hist, follows[0], follows[1], follows[2], new_hist


def use_followup(choice: str, chat_history: list):
    return choice, chat_history


def handle_upload(files: list) -> str:
    if not files:
        return "No files uploaded."
    saved = 0
    DATA_DIR.mkdir(exist_ok=True, parents=True)
    for f in files:
        if f.name.lower().endswith(".pdf"):
            shutil.copyfile(f.name, DATA_DIR / Path(f.name).name)
            saved += 1
    return f"Saved {saved} PDF(s) to {DATA_DIR}.\n{index_pdfs()}"


with gr.Blocks(theme="soft") as demo:
    gr.Markdown(
        "# 🔒 Offline PDF RAG Chatbot\n"
        "Fully local: GPT4All + MiniLM embeddings + Chroma"
        + (" + Graph RAG" if GRAPH_RAG else "")
        + ".\nAsk questions about your indexed PDFs, or click a suggested follow-up."
    )

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📄 PDFs")
            uploader = gr.Files(file_count="multiple", file_types=[".pdf"], label="Upload PDFs")
            upload_btn = gr.Button("Upload & Reindex")
            index_btn = gr.Button("Reindex from data folder")
            status = gr.Textbox(label="Status", interactive=False)

        with gr.Column(scale=3):
            chatbot = gr.Chatbot(height=420, show_copy_button=True)
            msg = gr.Textbox(placeholder="Type your question and press Enter...", label="Your Question")
            send = gr.Button("Send", variant="primary")

            gr.Markdown("#### Suggested follow-ups")
            with gr.Row():
                s1 = gr.Button("…", interactive=True)
                s2 = gr.Button("…", interactive=True)
                s3 = gr.Button("…", interactive=True)

            state_history = gr.State([])  # [[user, assistant], ...]

    send.click(respond, [msg, state_history], [msg, chatbot, s1, s2, s3, state_history])
    msg.submit(respond, [msg, state_history], [msg, chatbot, s1, s2, s3, state_history])

    s1.click(use_followup, [s1, state_history], [msg, chatbot])
    s2.click(use_followup, [s2, state_history], [msg, chatbot])
    s3.click(use_followup, [s3, state_history], [msg, chatbot])

    upload_btn.click(handle_upload, [uploader], [status])
    index_btn.click(index_pdfs, outputs=[status])


if __name__ == "__main__":
    try:
        print(index_pdfs())
    except Exception as e:
        print(f"[WARN] Indexing error at startup: {e}")
    demo.launch(server_name="127.0.0.1", server_port=int(os.getenv("PORT", "7864")))
