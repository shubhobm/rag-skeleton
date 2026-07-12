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

1. **Create and activate a virtual environment** (from the repo root):

   ```bash
   python -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   ```

2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

3. **Create your `.env` file** by copying the template:

   ```bash
   cp .env.example .env
   ```

   This creates a `.env` file **in the repo root** (next to `README.md` and
   `requirements.txt`) — this is where all API keys go. `backend/main.py`
   loads it automatically via `python-dotenv`, and `scripts/generate_llm.py`
   loads it too, so you never need to `export` keys manually in your shell.

4. **Add API keys to `.env` (optional).** The app works out of the box in
   retrieval-only mode with no keys at all — embeddings run locally via
   sentence-transformers. Keys are only needed if you want the "generate
   answer" step (synthesizing an answer from retrieved chunks with an LLM).
   Open `.env` in an editor and fill in whichever of these you plan to use:

   ```bash
   # .env
   OPENAI_API_KEY=sk-...
   TOGETHER_API_KEY=...
   ```

   | Variable | Required for | Get a key at |
   |---|---|---|
   | `OPENAI_API_KEY` | "gpt-5-nano (OpenAI)" answer model | https://platform.openai.com/api-keys |
   | `TOGETHER_API_KEY` | "gpt-oss-20b (Together AI)" and "gemma-3n-E4B-it (Together AI)" answer models | https://api.together.ai/settings/api-keys |

   You only need the key(s) for the answer model(s) you intend to use — e.g.
   if you'll only ever pick "gpt-5-nano (OpenAI)", you can leave
   `TOGETHER_API_KEY` blank. Leaving both blank still lets you use the app;
   the "Answer model" dropdown will just have no working option ("None" /
   retrieval-only still works).

   **Never commit `.env`** — it's already listed in `.gitignore`, so `git
   status` won't show it. Don't paste real keys into `.env.example` (that
   file stays tracked and empty, as a template for others).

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
scripts/
  generate_llm.py # CLI: batch-generate LLM responses for a JSONL of inputs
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
