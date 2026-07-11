# RAG Parameter Lab

A teaching skeleton: drop in documents, then tune retrieval parameters and see
how they change what gets retrieved (and, optionally, the generated answer).

## Stack

- **FastAPI** — the API layer (`/documents`, `/query`, etc.), in `backend/`
- **Gradio** — the UI, mounted on the same FastAPI app at `/`, in `ui/`
- **ChromaDB** — embedded, persistent vector store (no server to run; data
  lives in `data/chroma/`)
- **sentence-transformers** — local embedding models (no API key required)
- **OpenAI / Together AI** (optional) — answer synthesis from retrieved chunks,
  pick between gpt-5-nano (OpenAI), gpt-oss-20b (Together AI), or
  gemma-3n-E4B-it (Together AI)

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # optional: add OPENAI_API_KEY / TOGETHER_API_KEY to enable answer generation
```

## Run

```bash
uvicorn backend.main:app --reload
```

Open http://127.0.0.1:8000 — the Gradio UI is mounted at `/`. The raw API docs
are at http://127.0.0.1:8000/docs.

## What students can tune

| Parameter | Where | Effect |
|---|---|---|
| `chunk_size` / `chunk_overlap` | Ingest tab | How documents are split before embedding |
| Embedding model | Both tabs | MiniLM (fast) vs MPNet (balanced) vs BGE-small (retrieval-tuned) — each gets its own collection |
| `top_k` | Query tab | How many chunks are retrieved |
| Hybrid weight | Query tab | Retrieval blends embedding similarity with BM25 keyword search. 1.0 = pure embedding search, 0.0 = pure keyword search |
| Answer model | Query tab | "None" = inspect raw retrieval only. Otherwise synthesizes an answer from the chunks with the chosen LLM, to see how retrieval quality affects the final answer |

## Project layout

```
backend/
  config.py       # paths, embedding model registry, answer model
  schemas.py      # pydantic request/response models
  chunking.py     # chunk_size/chunk_overlap splitter (no hidden magic)
  vectorstore.py  # Chroma wrapper: add/query/reset, hybrid (embedding + BM25) scoring
  ingest.py       # pdf/docx/txt -> plain text
  generate.py     # optional answer synthesis via OpenAI / Together AI
  main.py         # FastAPI app + endpoints, mounts the Gradio UI
ui/
  gradio_app.py   # Blocks UI: Ingest tab + Query tab
data/
  uploads/        # (unused placeholder — files are read in-memory)
  chroma/         # persistent vector store
```

## Suggested assignment

1. Ingest the same document with two different `chunk_size` values. Ask the
   same question and compare retrieved chunks.
2. Switch embedding models and compare retrieval quality on a question whose
   answer uses different wording than the source document.
3. Compare a question with exact keyword overlap against one that's phrased
   differently from the source text — sweep `hybrid_weight` from 0 (pure
   keyword) to 1 (pure embedding) and show how the top result shifts.
4. Pick an answer model and show a case where bad retrieval parameters
   (too-small `top_k`, wrong embedding model) produce a wrong or
   under-supported answer, then fix the parameters. Try the same question
   across different answer models to compare how each handles weak context.
