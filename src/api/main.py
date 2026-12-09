import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv(override=True)
if not os.environ.get("GOOGLE_API_KEY") and os.environ.get("GEMINI_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]

import json
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, field_validator
from sse_starlette.sse import EventSourceResponse
from langchain_core.documents import Document
from src.orchestrator import run_rag_pipeline, stream_rag_pipeline
from src.retrieval.hybrid_search import QdrantHybridSearch, parse_uploaded_file, chunk_text


def validate_startup() -> dict:
    """Validate required runtime configuration at startup.

    Fails fast with a clear, actionable error instead of crashing mid-request
    with a confusing ``AttributeError`` when the configured provider's API key
    is missing or Qdrant is unreachable.
    """
    problems = []
    provider = os.getenv("LLM_PROVIDER", "gemini").lower()

    # Check the API key for the configured provider.
    if provider == "groq":
        if not os.environ.get("GROQ_API_KEY"):
            problems.append(
                "GROQ_API_KEY is not set. Add it to .env (free key at "
                "https://console.groq.com) or set LLM_PROVIDER=gemini."
            )
    else:
        if not os.environ.get("GOOGLE_API_KEY") and not os.environ.get("GEMINI_API_KEY"):
            problems.append(
                "GOOGLE_API_KEY (or GEMINI_API_KEY) is not set. Copy .env.example to "
                ".env and add a real key."
            )

    # Qdrant is required for retrieval and ingestion.
    qdrant_ok = False
    try:
        from src.retrieval.hybrid_search import get_qdrant_client

        get_qdrant_client().get_collections()
        qdrant_ok = True
    except Exception as exc:  # noqa: BLE001
        problems.append(
            f"Qdrant is unreachable: {exc}. Start it with 'docker compose up -d qdrant' "
            "or ensure Qdrant is running on localhost:6333."
        )

    if problems:
        raise RuntimeError("Startup validation failed:\n  - " + "\n  - ".join(problems))

    return {"qdrant": qdrant_ok, "llm_provider": provider}


@asynccontextmanager
async def lifespan(app: FastAPI):
    validate_startup()
    yield


app = FastAPI(
    title="Multi-Agent RAG Orchestrator API",
    version="1.0.0",
    description="Production API with streaming and self-correction reflection loops.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class QueryRequest(BaseModel):
    query: str
    thread_id: str = None
    web_search_enabled: bool = True

    @field_validator("query")
    @classmethod
    def _query_non_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("query must not be empty")
        if len(v) > 4000:
            raise ValueError("query exceeds 4000 characters")
        return v


class IngestTextRequest(BaseModel):
    text: str
    source: str = "api"
    chunk_size: int = 500
    chunk_overlap: int = 100


@app.get("/health")
def health_check():
    """Probe runtime dependencies instead of always returning healthy."""
    qdrant_ok = False
    qdrant_detail = "not checked"
    try:
        from src.retrieval.hybrid_search import get_qdrant_client

        get_qdrant_client().get_collections()
        qdrant_ok = True
        qdrant_detail = "reachable"
    except Exception as exc:  # noqa: BLE001
        qdrant_detail = f"unreachable: {exc}"

    provider = os.getenv("LLM_PROVIDER", "gemini").lower()

    if provider == "groq":
        llm_ok = bool(os.environ.get("GROQ_API_KEY"))
        llm_key_name = "GROQ_API_KEY"
    else:
        llm_ok = bool(os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY"))
        llm_key_name = "GOOGLE_API_KEY"

    deps = {
        "qdrant": {"ok": qdrant_ok, "detail": qdrant_detail},
        "llm": {"ok": llm_ok, "provider": provider, "detail": "configured" if llm_ok else f"missing {llm_key_name}"},
    }
    overall = "healthy" if all(d["ok"] for d in deps.values()) else "degraded"
    return {"status": overall, "service": "multi-agent-rag-api", "dependencies": deps}

@app.post("/api/v1/query")
async def process_query(request: QueryRequest):
    """
    Executes the full RAG pipeline and returns the final state payload.
    """
    try:
        result = await run_rag_pipeline(
            user_query=request.query,
            thread_id=request.thread_id,
            web_search_enabled=request.web_search_enabled,
        )
        return {
            "thread_id": request.thread_id,
            "response": result.get("generated_response"),
            "fallback_mode": result.get("fallback_mode", False),
            "execution_logs": result.get("execution_logs", [])
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/v1/stream")
async def stream_query(request: QueryRequest):
    """
    Streams step-by-step state events via Server-Sent Events (SSE).
    """
    async def event_generator():
        async for event in stream_rag_pipeline(user_query=request.query, thread_id=request.thread_id, web_search_enabled=request.web_search_enabled):
            yield {
                "event": "state_update",
                "data": json.dumps(event, default=str)
            }

    return EventSourceResponse(event_generator())


@app.post("/api/v1/ingest/text")
async def ingest_text(request: IngestTextRequest):
    """Ingest raw text: chunk, embed, and index into Qdrant."""
    try:
        chunks = chunk_text(
            request.text,
            chunk_size=request.chunk_size,
            chunk_overlap=request.chunk_overlap,
        )
        if not chunks:
            raise HTTPException(
                status_code=400, detail="No text content to ingest after chunking."
            )

        docs = [
            Document(
                page_content=c,
                metadata={"source": request.source, "chunk": i},
            )
            for i, c in enumerate(chunks)
        ]

        retriever = QdrantHybridSearch()
        retriever.add_documents(docs)
        stats = retriever.get_index_stats()

        return {
            "status": "ingested",
            "chunks_added": len(docs),
            "source": request.source,
            "index_stats": stats,
        }
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/ingest/file")
async def ingest_file(
    file: UploadFile = File(...),
    source: str = Form(None),
    chunk_size: int = Form(500),
    chunk_overlap: int = Form(100),
):
    """Ingest an uploaded file (.pdf, .txt, .md, .docx): parse, chunk, embed, index."""
    try:
        file_bytes = await file.read()
        filename = source or file.filename or "upload"
        text = parse_uploaded_file(file_bytes, filename)

        chunks = chunk_text(
            text, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        if not chunks:
            raise HTTPException(
                status_code=400, detail="No text content extracted from file."
            )

        docs = [
            Document(
                page_content=c,
                metadata={"source": filename, "chunk": i},
            )
            for i, c in enumerate(chunks)
        ]

        retriever = QdrantHybridSearch()
        retriever.add_documents(docs)
        stats = retriever.get_index_stats()

        return {
            "status": "ingested",
            "chunks_added": len(docs),
            "source": filename,
            "index_stats": stats,
        }
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(e))