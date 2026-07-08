"""
Offline PDF RAG — command-line REPL.

A terminal version of the offline RAG pipeline (no Gradio):
  - LLM:        GPT4All (local, no API key)
  - Embeddings: sentence-transformers/all-MiniLM-L6-v2
  - Vector DB:  Chroma (persistent, on disk)

Drop PDFs into ../sample_docs, then run:
    python rag_cli.py
Type a question at the prompt; press Enter on an empty line to quit.
"""

import os
from pathlib import Path
from typing import List, Dict

from pypdf import PdfReader
import chromadb
from chromadb.utils import embedding_functions
from gpt4all import GPT4All

# ====== Config (override via environment variables) ======
MODEL_PATH = os.getenv(
    "GPT4ALL_MODEL_PATH",
    os.path.expanduser(
        "~/Library/Application Support/nomic.ai/GPT4All/"
        "Meta-Llama-3-8B-Instruct.Q4_0.gguf"
    ),
)
DATA_DIR = os.getenv("DATA_DIR", "../sample_docs")
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_store")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "local_docs")
CHUNK_CHARS = int(os.getenv("CHUNK_CHARS", "1200"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
TOP_K = int(os.getenv("TOP_K", "4"))
# =========================================================

# --- GPT4All (local LLM) ---
gpt = GPT4All(MODEL_PATH)

# --- Embeddings + Chroma ---
use_tfidf_fallback = False
try:
    emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
except Exception as e:
    print(f"[WARN] sentence-transformers not available ({e}). Falling back to lexical retrieval.")
    emb_fn = None
    use_tfidf_fallback = True

chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
if use_tfidf_fallback:
    collection = chroma_client.get_or_create_collection(name=COLLECTION_NAME)
else:
    collection = chroma_client.get_or_create_collection(
        name=COLLECTION_NAME, embedding_function=emb_fn
    )


# --- PDF loading & chunking (keeps page numbers for citations) ---
def load_pdf_pages(path: str):
    reader = PdfReader(path)
    pages = []
    for idx, page in enumerate(reader.pages):
        try:
            pages.append((idx + 1, page.extract_text() or ""))
        except Exception:
            pages.append((idx + 1, ""))
    return pages


def chunk_text(text: str, max_chars: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP):
    text = " ".join(text.split())
    if not text:
        return []
    step = max(max_chars - overlap, 1)
    return [text[i:i + max_chars] for i in range(0, len(text), step)]


def index_folder(folder: Path):
    """Add any not-yet-indexed chunks from PDFs in `folder` to the collection."""
    folder = folder.expanduser().resolve()
    folder.mkdir(exist_ok=True, parents=True)
    pdf_paths = list(folder.glob("*.pdf"))
    if not pdf_paths:
        print(f"No PDFs found in {folder} (drop a couple PDFs in there and rerun).")
        return

    ids, docs, metas = [], [], []
    for pdf_path in pdf_paths:
        try:
            for pnum, ptext in load_pdf_pages(str(pdf_path)):
                for j, chunk in enumerate(chunk_text(ptext)):
                    ids.append(f"{pdf_path.name}:p{pnum}#c{j}")
                    docs.append(chunk)
                    metas.append({"source": pdf_path.name, "page": pnum, "chunk": j})
        except Exception as e:
            print(f"[WARN] Failed to read {pdf_path}: {e}")

    if not ids:
        print("Found PDFs but no text was extracted.")
        return

    existing = set()
    if collection.count() > 0:
        res = collection.get(limit=1_000_000)
        existing = set(res.get("ids") or [])

    new_ids, new_docs, new_metas = [], [], []
    for i, id_ in enumerate(ids):
        if id_ not in existing:
            new_ids.append(id_)
            new_docs.append(docs[i])
            new_metas.append(metas[i])

    if new_ids:
        collection.add(ids=new_ids, documents=new_docs, metadatas=new_metas)
        print(f"Indexed {len(new_ids)} new chunks from {len(pdf_paths)} file(s).")
    else:
        print("No new chunks to add (already indexed).")


def retrieve(query: str, k: int = TOP_K) -> List[Dict[str, str]]:
    if not use_tfidf_fallback:
        res = collection.query(query_texts=[query], n_results=k)
        out = []
        n = len(res["ids"][0]) if res and res["ids"] else 0
        for i in range(n):
            out.append({
                "id": res["ids"][0][i],
                "text": res["documents"][0][i],
                "source": res["metadatas"][0][i].get("source", "unknown"),
            })
        return out

    # Lexical fallback: rank all docs by simple substring score.
    all_docs = collection.get(include=["documents", "metadatas"])
    scored = []
    q_low = query.lower()
    for i, text in enumerate(all_docs.get("documents", []) or []):
        score = text.lower().count(q_low) * 10 + min(len(text), 1500) / 1500.0
        scored.append((score, i))
    ranked = sorted(scored, key=lambda x: x[0], reverse=True)[:k]
    return [{
        "id": all_docs["ids"][idx],
        "text": all_docs["documents"][idx],
        "source": all_docs["metadatas"][idx].get("source", "unknown"),
    } for _, idx in ranked]


def synthesize_answer(query: str, chunks) -> str:
    joined = "\n\n---\n\n".join(
        f"[{c['source']} | {c['id']}]\n{c['text'][:1500]}" for c in chunks
    )
    prompt = f"""You are a careful assistant. Use ONLY the given context.
If the answer is not in the context, reply:
"I don't know from the provided documents."
Cite sources inline like [source.pdf:pX#cY].

CONTEXT:
{joined}

QUESTION: {query}

FINAL ANSWER (with inline [source] citations):
"""
    with gpt.chat_session() as session:
        return session.generate(prompt, max_tokens=500, temp=0.2)


if __name__ == "__main__":
    index_folder(Path(DATA_DIR))

    print("\nType a question (or press Enter to exit):")
    while True:
        try:
            q = input("> ").strip()
        except EOFError:
            break
        if not q:
            break

        top = retrieve(q, k=TOP_K)
        if not top:
            print("No matches found.")
            continue
        print("\n" + synthesize_answer(q, top) + "\n")
