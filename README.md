# 📚 Private PDF RAG

A Retrieval-Augmented Generation (RAG) app that answers questions about **your
own PDFs** with inline source citations. It ships in two interchangeable
flavors that share the same retrieval core:

| Variant | LLM | Runs offline? | Extra |
| --- | --- | --- | --- |
| [`GPT4All/`](GPT4All/) | Local **GPT4All** model (`.gguf`) | ✅ Fully offline | Optional **Graph RAG** layer |
| [`Purdue_GenAI/`](Purdue_GenAI/) | Hosted **OpenAI-compatible** API | ❌ Needs API key | — |

Both index PDFs into a local **Chroma** vector store using
**`all-MiniLM-L6-v2`** embeddings, retrieve the most relevant chunks for a
question, and ask an LLM to synthesize a cited answer. Each app offers a
**Gradio** chat UI and a **command-line REPL**, and both suggest follow-up
questions to keep exploring.

> Built as a research project with Dr. Guang Lin to explore local/private
> RAG pipelines.

---

## How it works

```
                ┌─────────────┐   extract    ┌────────────┐   MiniLM    ┌──────────────┐
   PDFs  ─────► │  pypdf      │ ───text────► │  chunker   │ ──embed───► │  Chroma DB   │
                └─────────────┘              └────────────┘             └──────┬───────┘
                                                                               │
                                              question ───► retrieve top-k ────┤
                                                                               ▼
                                                    ┌───────────────────────────────┐
                                                    │  vector search  (+ Graph RAG)  │
                                                    └───────────────┬───────────────┘
                                                                    ▼
                                                    ┌───────────────────────────────┐
                                                    │  LLM synthesizes cited answer  │
                                                    │  (GPT4All  or  hosted API)     │
                                                    └───────────────────────────────┘
```

**Pipeline stages**

1. **Load & chunk** — `pypdf` extracts text; it's split into overlapping
   character windows (default 1200 chars / 150 overlap).
2. **Embed & index** — chunks are embedded with `all-MiniLM-L6-v2` and stored
   in a persistent Chroma collection. If embeddings are unavailable, retrieval
   degrades gracefully to a lexical (substring-score) fallback.
3. **Retrieve** — the top-k most similar chunks are fetched for each question.
4. **Synthesize** — the LLM is prompted to answer *using only the retrieved
   context* and to cite sources inline (e.g. `[report.pdf#3]`). If the answer
   isn't in the documents, it says so instead of hallucinating.
5. **Follow-ups** — the LLM proposes a few next questions to explore.

### Graph RAG (offline variant only)

The offline app can build a lightweight knowledge graph over the corpus:
**spaCy** extracts entities per chunk, **networkx** links entities that are
co-mentioned, and at query time the app expands from the question's entities
to pull in related chunks. These are **fused** with the vector-search hits and
re-ranked. Toggle it with `GRAPH_RAG=1|0`. It falls back cleanly if spaCy or
networkx aren't installed.

---

## Quick start

Requires **Python 3.10+**. Pick a variant below.

### Option A — Offline (GPT4All)

Everything runs locally; no API key needed.

```bash
cd GPT4All
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# One-time: download the embedding model locally
python download_minilm.py

# Optional: enable Graph RAG entity extraction
python -m spacy download en_core_web_sm

# Download a GPT4All model (.gguf) via the GPT4All app (gpt4all.io),
# then point the app at it:
export GPT4ALL_MODEL_PATH="/path/to/Meta-Llama-3-8B-Instruct.Q4_0.gguf"
```

Add PDFs to [`sample_docs/`](sample_docs/), then run either interface:

```bash
python app.py       # Gradio UI at http://127.0.0.1:7864
python rag_cli.py   # terminal REPL
```

### Option B — Hosted API (Purdue GenAI)

```bash
cd Purdue_GenAI
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Configure your key (see .env.example at the repo root)
cp ../.env.example .env   # then edit .env and set GENAI_API_KEY
python hello_genai.py     # smoke-test the endpoint
```

Add PDFs to [`sample_docs/`](sample_docs/), then run:

```bash
python app.py       # Gradio UI
python rag_cli.py   # terminal REPL
```

The endpoint defaults to Purdue's GenAI gateway but works with **any
OpenAI-compatible API** — override `LLM_BASE_URL` and `LLM_MODEL` in `.env`.

---

## Configuration

All settings are environment variables (put them in `.env` or `export` them).
See [`.env.example`](.env.example) for the full list.

| Variable | Default | Applies to | Description |
| --- | --- | --- | --- |
| `GENAI_API_KEY` | — | Purdue | API key for the hosted LLM |
| `LLM_BASE_URL` | Purdue gateway | Purdue | OpenAI-compatible endpoint |
| `LLM_MODEL` | `llama4:latest` | Purdue | Model name |
| `GPT4ALL_MODEL_PATH` | Llama-3-8B path | GPT4All | Local `.gguf` model file |
| `GPT4ALL_DEVICE` | `cpu` | GPT4All | `cpu` or `gpu` |
| `GRAPH_RAG` | `1` | GPT4All | Enable/disable Graph RAG |
| `DATA_DIR` | `../sample_docs` | both | Folder of PDFs to index |
| `CHROMA_PATH` | `./chroma_store` | both | Vector store location |
| `TOP_K` | `4` | both | Chunks retrieved per query |
| `CHUNK_CHARS` / `CHUNK_OVERLAP` | `1200` / `150` | both | Chunking window |

---

## Project layout

```
.
├── README.md
├── .env.example            # template for secrets/config
├── .gitignore
├── sample_docs/            # drop your PDFs here (git-ignored)
├── GPT4All/                # offline variant
│   ├── app.py              # Gradio UI + vector + Graph RAG
│   ├── rag_cli.py          # terminal REPL
│   ├── download_minilm.py  # fetch the embedding model locally
│   └── requirements.txt
└── Purdue_GenAI/           # hosted-API variant
    ├── app.py              # Gradio UI
    ├── rag_cli.py          # terminal REPL (with follow-up chooser)
    ├── hello_genai.py      # endpoint smoke test
    └── requirements.txt
```

Generated artifacts (`chroma_store/`, `graph_store/`, downloaded models, the
Python venv) are git-ignored and rebuilt locally on first run.

---

## Tech stack

**Python** · [ChromaDB](https://www.trychroma.com/) ·
[sentence-transformers](https://www.sbert.net/) (all-MiniLM-L6-v2) ·
[GPT4All](https://gpt4all.io/) · [Gradio](https://www.gradio.app/) ·
[pypdf](https://pypdf.readthedocs.io/) · [spaCy](https://spacy.io/) +
[networkx](https://networkx.org/) (Graph RAG) · OpenAI Python SDK.

## Notes & limitations

- Retrieval falls back to lexical scoring if embeddings can't load, so the app
  still runs — but answer quality is best with the MiniLM embeddings.
- Chunking is character-based (simple and dependency-free); token-aware
  chunking would improve boundaries on dense documents.
- Answers are grounded in the retrieved context and cite sources, but the
  usual LLM caveats apply — verify anything important against the source PDF.

## License

Released under the [MIT License](LICENSE).
