"""
PDF RAG — command-line REPL, backed by a hosted OpenAI-compatible LLM.

Terminal version of app.py: local retrieval (MiniLM + Chroma) with
generation delegated to Purdue's GenAI gateway. It also suggests follow-up
questions and lets you drill into them interactively.

Set GENAI_API_KEY in a .env file (see ../.env.example), then run:
    python rag_cli.py
"""

import os, glob
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from pypdf import PdfReader
import chromadb
from chromadb.utils import embedding_functions

# Setup
load_dotenv()
GENAI_KEY = os.getenv("GENAI_API_KEY")
assert GENAI_KEY, "Missing GENAI_API_KEY in .env (see ../.env.example)"

# LLM client (any OpenAI-compatible endpoint)
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://genai.rcac.purdue.edu/api")
LLM_MODEL = os.getenv("LLM_MODEL", "llama4:latest")
llm = OpenAI(base_url=LLM_BASE_URL, api_key=GENAI_KEY)

# Chroma 
chroma_client = chromadb.PersistentClient(path="./chroma_store")
collection = chroma_client.get_or_create_collection(
    name="local_docs",
    embedding_function=embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    ),
)

# Simple loaders 
def load_pdf_text(path: str) -> str:
    reader = PdfReader(path)
    parts = []
    for page in reader.pages:
        try:
            parts.append(page.extract_text() or "")
        except Exception:
            parts.append("")
    return "\n".join(parts)

def chunk_text(text: str, max_tokens: int = 800, overlap: int = 100):
    step = max_tokens - overlap
    return [text[i:i+max_tokens] for i in range(0, len(text), step)]

# Index any new PDFs under sample_docs
data_dir = Path("../sample_docs")
data_dir.mkdir(exist_ok=True)

docs = []
for pdf_path in glob.glob(str(data_dir / "*.pdf")):
    try:
        raw = load_pdf_text(pdf_path)
        for j, chunk in enumerate(chunk_text(raw)):
            docs.append({
                "id": f"{Path(pdf_path).name}-{j}",
                "text": chunk,
                "source": Path(pdf_path).name
            })
    except Exception as e:
        print(f"[WARN] Failed to read {pdf_path}: {e}")

if docs:
    collection.add(
        ids=[d["id"] for d in docs],
        documents=[d["text"] for d in docs],
        metadatas=[{"source": d["source"]} for d in docs],
    )
    print(f"Indexed {len(docs)} chunks from {len(set(d['source'] for d in docs))} file(s).")
else:
    print("No PDFs found in ./sample_docs (drop a couple PDFs in there and rerun).")

# Retrieval & Synthesis 
def retrieve(query: str, k: int = 4):
    res = collection.query(query_texts=[query], n_results=k)
    chunks = []
    for i in range(len(res["ids"][0])):
        chunks.append({
            "id": res["ids"][0][i],
            "text": res["documents"][0][i],
            "source": res["metadatas"][0][i]["source"],
        })
    return chunks

def synthesize_answer(query: str, chunks):
    context = "\n\n---\n\n".join(
        [f"[{c['source']} | {c['id']}]\n{c['text'][:1500]}" for c in chunks]
    )
    prompt = f"""You are a helpful assistant!
Use the CONTEXT to answer the USER QUESTION concisely. Cite sources by filename in square brackets.

CONTEXT:
{context}

USER QUESTION: {query}

FINAL ANSWER (with inline [source] citations):"""
    resp = llm.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role":"user","content": prompt}],
        temperature=0.2,
    )
    return resp.choices[0].message.content.strip()

# Follow-up questions suggestion 
def suggest_followups(user_question: str, assistant_answer: str, n: int = 3):
    """Ask the LLM to propose n concise follow-up questions."""
    prompt = f"""You are helping a user explore a topic deeper.
Given the USER QUESTION and the ASSISTANT ANSWER, propose {n} concise, helpful follow-up questions the user might ask next.
Rules:
- Keep each question on a single line.
- No numbering or extra text, just the questions.
- Make them diverse (clarification, deeper dive, and application-oriented).

USER QUESTION:
{user_question}

ASSISTANT ANSWER:
{assistant_answer}

Return exactly {n} lines:
"""
    resp = llm.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role":"user","content": prompt}],
        temperature=0.5,
    )
    # Split and clean; ensure exactly n items if possible
    lines = [l.strip("- •\t ").rstrip("?") + "?" for l in resp.choices[0].message.content.splitlines() if l.strip()]
    # Deduplicate while preserving order
    seen = set()
    uniq = []
    for q in lines:
        if q not in seen:
            uniq.append(q)
            seen.add(q)
        if len(uniq) == n:
            break
    # If the model returned fewer than n, pad with generic fallbacks
    while len(uniq) < n:
        uniq.append("Can you expand on the key assumptions?")
    return uniq

# wrapper to ask & display 
def ask_and_answer(q: str):
    top = retrieve(q, k=4)
    if not top:
        print("No matches found in vector store.")
        return None, []
    ans = synthesize_answer(q, top)
    print("\n" + ans + "\n")
    follows = suggest_followups(q, ans, n=3)
    print("You could ask next:")
    for i, fq in enumerate(follows, 1):
        print(f"  [{i}] {fq}")
    return ans, follows

if __name__ == "__main__":
    print("\nType a question (or just press Enter to exit):")
    while True:
        try:
            q = input("> ").strip()
        except EOFError:
            break
        if not q:
            break

        _, followups = ask_and_answer(q)

        # Follow-up chooser
        while True:
            nxt = input("\nPick 1-3 for a suggested follow-up, type a new question, or press Enter to exit:\n> ").strip()
            if not nxt:
                raise SystemExit(0)
            if nxt in {"1", "2", "3"}:
                chosen = followups[int(nxt) - 1]
                print(f"\n→ Asking: {chosen}\n")
                _, followups = ask_and_answer(chosen)
                continue  
            else:
                
                print(f"\n→ Asking: {nxt}\n")
                _, followups = ask_and_answer(nxt)
                continue
