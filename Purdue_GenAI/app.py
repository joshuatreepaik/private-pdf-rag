"""
PDF RAG chatbot (Gradio UI) backed by a hosted, OpenAI-compatible LLM.

This variant sends generation requests to Purdue's GenAI gateway (any
OpenAI-compatible endpoint works). Retrieval is local:
  - Embeddings: sentence-transformers/all-MiniLM-L6-v2
  - Vector DB:  Chroma (persistent, on disk)

Set GENAI_API_KEY in a .env file (see ../.env.example), then run:
    python app.py
"""

import os, glob, shutil
from pathlib import Path
from typing import List, Tuple

import gradio as gr
from dotenv import load_dotenv
from pypdf import PdfReader
from openai import OpenAI
import chromadb
from chromadb.utils import embedding_functions

# Backend (RAG) Setup
load_dotenv()
GENAI_KEY = os.getenv("GENAI_API_KEY")
assert GENAI_KEY, "Missing GENAI_API_KEY in .env (see ../.env.example)"

# LLM client (any OpenAI-compatible endpoint)
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://genai.rcac.purdue.edu/api")
LLM_MODEL = os.getenv("LLM_MODEL", "llama4:latest")
llm = OpenAI(base_url=LLM_BASE_URL, api_key=GENAI_KEY)

# Chroma persistent store
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_store")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "local_docs")
DATA_DIR = Path(os.getenv("DATA_DIR", "../sample_docs"))
DATA_DIR.mkdir(exist_ok=True, parents=True)

chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = chroma_client.get_or_create_collection(
    name=COLLECTION_NAME,
    embedding_function=embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    ),
)

# PDF loader & chunker 
def load_pdf_text(path: str) -> str:
    reader = PdfReader(path)
    parts = []
    for page in reader.pages:
        try:
            parts.append(page.extract_text() or "")
        except Exception:
            parts.append("")
    return "\n".join(parts)

def chunk_text(text: str, max_chars: int = 800, overlap: int = 100) -> List[str]:
    step = max_chars - overlap
    return [text[i:i+max_chars] for i in range(0, len(text), step)]

# Indexing 
def index_pdfs() -> str:
    docs = []
    pdf_paths = glob.glob(str(DATA_DIR / "*.pdf"))
    for pdf_path in pdf_paths:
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
        chroma_client.delete_collection(COLLECTION_NAME)
        fresh = chroma_client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            ),
        )
        fresh.add(
            ids=[d["id"] for d in docs],
            documents=[d["text"] for d in docs],
            metadatas=[{"source": d["source"]} for d in docs],
        )
        global collection
        collection = fresh
        return f"Indexed {len(docs)} chunks from {len(set(d['source'] for d in docs))} file(s)."
    else:
        return "No PDFs found in ../sample_docs (drop PDFs there or use the uploader)."

# Retrieval 
def retrieve(query: str, k: int = 4):
    res = collection.query(query_texts=[query], n_results=k)
    chunks = []
    if not res or not res.get("ids") or not res["ids"][0]:
        return chunks
    for i in range(len(res["ids"][0])):
        chunks.append({
            "id": res["ids"][0][i],
            "text": res["documents"][0][i],
            "source": res["metadatas"][0][i]["source"],
        })
    return chunks

# Synthesis 
def synthesize_answer(query: str, chunks) -> str:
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

# Follow-up questions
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
    resp = llm.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role":"user","content": prompt}],
        temperature=0.5,
    )
    lines = [l.strip("- •\t ").rstrip("?") + "?" for l in resp.choices[0].message.content.splitlines() if l.strip()]
    out, seen = [], set()
    for q in lines:
        if q not in seen:
            out.append(q)
            seen.add(q)
        if len(out) == n:
            break
    while len(out) < n:
        out.append("Can you expand on the key assumptions?")
    return out

# Gradio UI logic
def respond(user_msg: str, chat_history: list) -> Tuple[str, list, str, str, str]:
    """
    Returns:
      assistant_msg, updated_history, s1, s2, s3 (follow-up button labels)
    """
    # Retrieve + answer
    chunks = retrieve(user_msg, k=4)
    if not chunks:
        assistant_msg = "I couldn't find relevant passages in your local_docs. Try reindexing or refining your question."
        follows = ["What sources are available?", "Can you reindex the PDFs?", "How should I rephrase my query?"]
    else:
        assistant_msg = synthesize_answer(user_msg, chunks)
        follows = suggest_followups(user_msg, assistant_msg, n=3)

    chat_history = chat_history + [[user_msg, assistant_msg]]
    return "", chat_history, follows[0], follows[1], follows[2]

def use_followup(choice: str, chat_history: list):
    return choice, chat_history

def handle_upload(files: list) -> str:

    if not files:
        return "No files uploaded."
    saved = 0
    DATA_DIR.mkdir(exist_ok=True, parents=True)
    for f in files:
        if f.name.lower().endswith(".pdf"):
            dest = DATA_DIR / Path(f.name).name
            shutil.copyfile(f.name, dest)
            saved += 1
    msg = f"Saved {saved} PDF(s) to {DATA_DIR}."
    msg2 = index_pdfs()
    return f"{msg}\n{msg2}"

# Launch UI
with gr.Blocks(theme="soft") as demo:
    gr.Markdown("# 📚 Local PDF RAG Chat\nAsk questions about your indexed PDFs. Click a suggested follow-up or type a new question.")

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📄 PDFs")
            uploader = gr.Files(file_count="multiple", file_types=[".pdf"], label="Upload PDFs")
            upload_btn = gr.Button("Upload & Reindex")
            index_btn = gr.Button("Reindex from ../sample_docs")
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

            state_history = gr.State([])  # [[user, assistant], ... ]

    # Wire up actions
    send.click(
        fn=respond,
        inputs=[msg, state_history],
        outputs=[msg, chatbot, s1, s2, s3],
    )
    msg.submit(
        fn=respond,
        inputs=[msg, state_history],
        outputs=[msg, chatbot, s1, s2, s3],
    )

    # Follow-up buttons pipe their label back into the input box
    s1.click(fn=use_followup, inputs=[s1, state_history], outputs=[msg, chatbot])
    s2.click(fn=use_followup, inputs=[s2, state_history], outputs=[msg, chatbot])
    s3.click(fn=use_followup, inputs=[s3, state_history], outputs=[msg, chatbot])

    # Upload & (re)index
    upload_btn.click(fn=handle_upload, inputs=[uploader], outputs=[status])
    index_btn.click(fn=lambda: index_pdfs(), inputs=None, outputs=[status])

if __name__ == "__main__":
    try:
        print(index_pdfs())
    except Exception as e:
        print(f"[WARN] Indexing error at startup: {e}")
    demo.launch()
