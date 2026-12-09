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
