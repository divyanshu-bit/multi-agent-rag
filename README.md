# Multi-Agent RAG

A self-correcting, multi-agent Retrieval-Augmented Generation (RAG) system built with
**LangGraph + Google Gemini + Qdrant**.

## Stack
- **Orchestration:** LangGraph `StateGraph` with reflection / self-correction loops
- **LLM:** Google Gemini (`gemini-3.5-flash` via `langchain-google-genai`)
- **Vector store:** Qdrant (dense, `all-MiniLM-L6-v2`) + BM25 (`rank_bm25`) fused with Reciprocal Rank Fusion
- **Reranking:** optional Cohere `rerank-english-v3.0`
- **Web fallback:** Tavily API with DuckDuckGo automatic fallback
- **API:** FastAPI with Server-Sent Events (SSE) streaming
- **UI:** Streamlit (`ui.py`), also integrable into the `nlp-15-projects` hub

## Graph nodes
`retrieve` → `grade_documents` → (`query_rewriter` loop on poor relevance / `generate`)
→ `hallucination_grader` → (`query_rewriter` loop on hallucination / `web_search` / `fallback`)

## Provider selection (LLM_PROVIDER)

Set `LLM_PROVIDER` in `.env` to choose the LLM backend:

- `LLM_PROVIDER=gemini` (default): uses `GOOGLE_API_KEY` / `GEMINI_API_KEY` with
  `ChatGoogleGenerativeAI` (`GEMINI_MODEL`, default `gemini-3.5-flash`).
- `LLM_PROVIDER=groq`: uses `GROQ_API_KEY` with `ChatOpenAI` pointed at Groq's
  OpenAI-compatible endpoint (`https://api.groq.com/openai/v1`). The model is
  controlled by `GROQ_MODEL` (default `openai/gpt-oss-20b`).

Get a free Groq key at https://console.groq.com and add `GROQ_API_KEY` to `.env`.

## Ingestion endpoints

The FastAPI server (`src.api.main`) exposes two ingestion endpoints:

- `POST /api/v1/ingest/text` — JSON body `{ text, source?, chunk_size?, chunk_overlap? }`;
  chunks and indexes raw text into Qdrant.
- `POST /api/v1/ingest/file` — multipart upload of `.pdf`, `.txt`, `.md`, `.docx`;
  parses, chunks, and indexes the file.

Both return `{"status": "ingested", "chunks_added": N, ...}` and raise `400` when no
text is extracted (e.g. a scanned/image-only PDF).

## Run locally
```bash
# 1. Copy env and fill in real keys
cp .env.example .env
# edit .env: set GOOGLE_API_KEY (and optionally TAVILY_API_KEY, COHERE_API_KEY)

# 2. Install deps
uv pip install -r requirements.txt

# 3. Start infrastructure
docker compose up -d   # Qdrant on 6333, Redis on 6379

# 4. Run the API
uv run uvicorn src.api.main:app --reload   # or: python -m uvicorn src.api.main:app

# 5. Run the UI
python -m streamlit run ui.py   # (venv python -m streamlit run ui.py on Windows)
```

## Tests
```bash
uv run pytest tests/
```

## Env vars
See `.env.example` for the full list (`GOOGLE_API_KEY`, `QDRANT_HOST`, `COHERE_API_KEY`, `TAVILY_API_KEY`, `REDIS_*`, LangSmith tracing).

## Notes
- `README.md`, `Dockerfile`, and `tests/eval_ragas.py` were previously empty placeholders; this README documents current behavior.
- Redis is defined in `docker-compose.yml` but is not yet consumed by any `src/` module.
