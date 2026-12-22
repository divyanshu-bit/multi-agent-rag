"""Streamlit UI for the Multi-Agent RAG project.

Standalone:  streamlit run ui.py
Via hub:     streamlit run nlp-15-projects/app.py  (select "16. Multi-Agent RAG
(Flagship)" from the sidebar)

The module is self-contained: it adds its own folder (and, when present, the
sibling nlp-15-projects repo) to ``sys.path`` so both ``src.orchestrator`` and
``common.ui_kit`` resolve whether run standalone or through the hub.
"""
from __future__ import annotations

import asyncio
import os
import sys
import uuid
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(override=True)

import streamlit as st

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent  # multi-agent-rag parent (= C:\Users\divya)
for _p in (str(HERE), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Make ``common.ui_kit`` available whether run standalone or via the hub.
NLP15 = ROOT / "nlp-15-projects"
if NLP15.exists() and str(NLP15) not in sys.path:
    sys.path.insert(0, str(NLP15))

try:
    from common.ui_kit import (  # type: ignore[no-redef]
        sample_buttons,
        kpi_card,
        kpi_row,
        section_header,
    )
except Exception:  # pragma: no cover - standalone without sibling repo

    def sample_buttons(samples, key_prefix="sample", n_cols=3, state_key=None):
        st.caption("One-click sample presets:")
        cols = st.columns(n_cols)
        chosen = None
        for i, (name, text) in enumerate(samples):
            with cols[i % n_cols]:
                if state_key is not None:
                    st.button(
                        f"Load {name}",
                        key=f"{key_prefix}_{i}",
                        on_click=lambda k=state_key, v=text: st.session_state.__setitem__(k, v),
                        use_container_width=True,
                    )
                else:
                    if st.button(f"Load {name}", key=f"{key_prefix}_{i}", use_container_width=True):
                        chosen = text
        return chosen

    def kpi_card(label, value, delta=None, help_text=None):
        st.metric(label=label, value=value, delta=delta, help=help_text)

    def kpi_row(cards):
        cards = list(cards)
        cols = st.columns(len(cards)) if cards else []
        for col, (label, value, delta) in zip(cols, cards):
            with col:
                st.metric(label, value, delta)

    def section_header(text, divider=True):
        st.subheader(text)
        if divider:
            st.divider()

st.set_page_config(page_title="Multi-Agent RAG", page_icon="\U0001F50D", layout="wide")

try:
    from src.orchestrator import run_rag_pipeline  # noqa: E402
except Exception as exc:  # pragma: no cover - heavy deps (langgraph/qdrant) optional for demo
    run_rag_pipeline = None
    _import_error = exc

try:  # ingestion helpers (lazy - optional heavy deps)
    from src.retrieval.hybrid_search import QdrantHybridSearch, parse_uploaded_file, chunk_text
    from langchain_core.documents import Document
except Exception:  # pragma: no cover
    QdrantHybridSearch = None  # type: ignore[assignment]
    parse_uploaded_file = None  # type: ignore[assignment]
    chunk_text = None  # type: ignore[assignment]
    Document = None  # type: ignore[assignment]

try:
    from src.agents.web_search import web_search_tool  # noqa: E402
except Exception:  # pragma: no cover
    web_search_tool = None  # type: ignore[assignment]

MAX_RETRIES_LABEL = 3

SAMPLES = [
    ("RAG components", "What are the core components of a multi-agent RAG system?"),
    ("Self-correction", "How does the reflection loop improve answer quality?"),
    ("Vector search", "Why use a vector database like Qdrant in RAG?"),
    ("Hybrid search", "What is reciprocal rank fusion in hybrid retrieval?"),
]



def render() -> None:
    section_header("Multi-Agent Corrective Hybrid RAG (Flagship)", divider=True)
    st.write(
        "Self-correcting RAG built with **LangGraph + Gemini + Qdrant (hybrid dense+BM25)**. "
        "The graph rewrites the query, retrieves via hybrid search, grades document "
        "relevance, generates, checks for hallucinations, and loops back to rewrite "
        "on failure — with bounded retries and optional Tavily/DuckDuckGo web fallback."
    )

    # ------------------------------------------------------------------ #
    # Controls
    # ------------------------------------------------------------------ #
    demo_mode = st.toggle(
        "Offline / In-Memory Demo Mode",
        value=True,
        help="Demonstrates the full self-correction loop without Qdrant/Gemini/Tavily.",
    )

    web_search_enabled = st.toggle(
        "Allow Web Search Fallback (Tavily)",
        value=True,
        help="When ON and local docs are insufficient, falls back to live web search. "
        "When OFF, triggers fallback_mode if no relevant local docs found.",
        disabled=demo_mode,
    )

    # Status badge
    _render_status_badge(demo_mode, web_search_enabled)

    st.divider()

    TEXT_KEY = "rag_input_text"
    PRESET_KEY = "rag_preset_text"
    if TEXT_KEY not in st.session_state:
        st.session_state[TEXT_KEY] = ""
    if PRESET_KEY not in st.session_state:
        st.session_state[PRESET_KEY] = ""
    sample_buttons(SAMPLES, key_prefix="rag_sample", state_key=PRESET_KEY)

    # If a preset button was clicked, its on_click wrote to PRESET_KEY.
    # Use that as the input and clear it so the widget doesn't conflict.
    preset_value = st.session_state.get(PRESET_KEY, "")
    if preset_value:
        st.session_state[TEXT_KEY] = preset_value
        st.session_state[PRESET_KEY] = ""

    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    # Display chat history
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg.get("trace"):
                with st.expander("Self-Correction Trace", expanded=False):
                    for line in msg["trace"]:
                        st.caption(line)
            if msg.get("sources"):
                with st.expander("Source Chunks", expanded=False):
                    for src in msg["sources"]:
                        st.write(src)

    # Text input (works with preset buttons + AppTest)
    text = st.text_area(
        "Enter your question",
        key=TEXT_KEY,
        height=140,
        placeholder="Type a question to research with the multi-agent graph...",
    )
    col_run, col_clear = st.columns([1, 1])
    run_btn = col_run.button("Run Pipeline", type="primary", use_container_width=True, key="rag_run")
    if col_clear.button("Clear", use_container_width=True, key="rag_clear"):
        st.session_state[TEXT_KEY] = ""
        st.rerun()

    user_input = None
    if run_btn:
        user_input = st.session_state.get(TEXT_KEY, "")

    if user_input:
        if demo_mode:
            st.info("Demo Mode: running the in-memory self-correction simulation.")
            _render_demo_result(user_input)
            st.session_state["messages"].append(
                {
                    "role": "assistant",
                    "content": "A multi-agent RAG system coordinates a retriever agent, "
                               "a grader agent, and a generation agent around a reflection "
                               "loop that rewrites the query when documents are not relevant "
                               "and regenerates when the answer is not grounded in the "
                               "retrieved facts.",
                    "trace": [
                        "Retriever Node: Fetched 0 document(s) via hybrid search.",
                        "Doc Grader: 0/0 documents deemed relevant.",
                        "Query Rewriter: rewritten query (retry 1)",
                        "Retriever Node: Fetched 2 document(s) via hybrid search.",
                        "Doc Grader: 2/2 documents deemed relevant.",
                        "Generation Agent: Generated final response.",
                        "Hallucination Grader: Is grounded = True",
                    ],
                }
            )
        else:
            if run_rag_pipeline is None:
                st.error(
                    f"Failed to import pipeline: {_import_error}. "
                    "Enable 'Offline / In-Memory Demo Mode' to run without infrastructure."
                )
            else:
                with st.spinner("Running multi-agent RAG pipeline..."):
                    try:
                        try:
                            result = asyncio.run(
                                run_rag_pipeline(
                                    user_input,
                                    thread_id=str(uuid.uuid4()),
                                    web_search_enabled=web_search_enabled,
                                )
                            )
                        except RuntimeError as loop_exc:
                            # Streamlit may already host an event loop; fall back
                            # to a fresh loop instead of crashing the callback.
                            if "running event loop" not in str(loop_exc):
                                raise
                            fallback_loop = asyncio.new_event_loop()
                            asyncio.set_event_loop(fallback_loop)
                            try:
                                result = fallback_loop.run_until_complete(
                                    run_rag_pipeline(
                                        user_input,
                                        thread_id=str(uuid.uuid4()),
                                        web_search_enabled=web_search_enabled,
                                    )
                                )
                            finally:
                                fallback_loop.close()
                    except Exception as exc:  # noqa: BLE001
                        provider = os.getenv("LLM_PROVIDER", "gemini").lower()
                        llm_name = "Groq" if provider == "groq" else "Gemini"
                        st.error(
                            f"Pipeline failed (Qdrant / {llm_name} may not be available). "
                            "Enable 'Offline / In-Memory Demo Mode' to run without infrastructure."
                        )
                        st.exception(exc)
                        return

                # Build trace and sources for chat history
                trace = result.get("execution_logs", [])
                sources = []
                for doc in result.get("retrieved_documents", []):
                    src = doc.metadata.get("source", "unknown")
                    chunk_idx = doc.metadata.get("chunk", "?")
                    sources.append(f"[Source: {src}, chunk #{chunk_idx}] {doc.page_content[:200]}...")

                st.session_state["messages"].append(
                    {
                        "role": "assistant",
                        "content": result.get("generated_response") or "_No response generated._",
                        "trace": trace,
                        "sources": sources,
                    }
                )

        # Clear the input after processing
        st.rerun()

    # ------------------------------------------------------------------ #
    # Knowledge Base + Ingestion (real mode only)
    # ------------------------------------------------------------------ #
    if not demo_mode:
        st.divider()
        _render_knowledge_base()
        _render_ingest_section()

    with st.expander("Architecture & notes", expanded=False):
        st.markdown(
            "- **Nodes:** `retrieve` → `grade_documents` → `query_rewriter` (loop) / "
            "`generate` → `hallucination_grader` → `query_rewriter` (loop) / `web_search` "
            "(fallback) / `fallback`\n"
            "- **Search:** Dense (all-MiniLM-L6-v2 via Qdrant) + BM25 (rank_bm25) fused "
            "with Reciprocal Rank Fusion, optional Cohere rerank\n"
            "- **Web fallback:** Tavily API with DuckDuckGo automatic fallback\n"
            "- Standalone: `streamlit run ui.py`\n"
            "- Hub: `streamlit run nlp-15-projects/app.py`\n"
            "- Live mode requires Qdrant (server or local `./qdrant_local`) and `GOOGLE_API_KEY` (gemini) or `GROQ_API_KEY` (groq)."
        )


def _render_result(result: dict, web_search_enabled: bool) -> None:
    """Render the pipeline result with citations, correction trace, and sources."""
    c1, c2, c3, c4 = st.columns(4)
    kpi_card("Context Relevant", "Yes" if result.get("is_context_relevant") else "No")
    kpi_card("Hallucination Free", "Yes" if result.get("is_hallucination_free") else "No")
    kpi_card("Fallback Mode", "Yes" if result.get("fallback_mode") else "No")
    kpi_card("Retries", result.get("retry_count", 0))

    st.divider()

    # 1. Grounded Answer
    st.subheader("Grounded Answer")
    response = result.get("generated_response") or "_No response generated._"
    st.write(response)

    # 2. Self-Correction Trace
    st.subheader("Self-Correction Trace")
    logs = result.get("execution_logs", [])
    if logs:
        for i, log in enumerate(logs, 1):
            st.caption(f"{i}. {log}")
    else:
        st.caption("No execution logs available.")

    # 3. Expandable Source Chunks / Web Snippets
    st.subheader("Source Chunks")
    docs = result.get("retrieved_documents", [])
    if docs:
        for i, doc in enumerate(docs, 1):
            src = doc.metadata.get("source", "unknown")
            with st.expander(f"Source {i} — {src}"):
                st.write(doc.page_content)
                meta = doc.metadata
                if meta.get("url"):
                    st.caption(f"URL: {meta['url']}")
                if meta.get("rerank_score") is not None:
                    st.caption(f"Rerank score: {meta['rerank_score']:.4f}")
    else:
        st.caption("No source documents retrieved.")

    # Web fallback notice
    if web_search_enabled and result.get("fallback_mode") is False:
        any_web = any("Web Search" in log for log in result.get("execution_logs", []))
        if any_web:
            st.info("This answer used web search results as source context.")


def _render_demo_result(query: str) -> None:
    """In-memory simulation of the self-correction loop (no infra required)."""
    logs = [
        "Session initialized with Thread ID: demo-00000000",
        "Retriever Node: Fetched 0 document(s) via hybrid search.",
        "Doc Grader: 0/0 documents deemed relevant.",
        "Query Rewriter: 'multi-agent RAG' -> 'multi-agent RAG architecture components' (retry 1)",
        "Retriever Node: Fetched 2 document(s) via hybrid search.",
        "Doc Grader: 2/2 documents deemed relevant.",
        "Generation Agent: Generated final response.",
        "Hallucination Grader: Is grounded = True",
    ]

    c1, c2, c3, c4 = st.columns(4)
    kpi_card("Context Relevant", "Yes")
    kpi_card("Hallucination Free", "Yes")
    kpi_card("Fallback Mode", "No")
    kpi_card("Retries", 2)

    st.divider()
    st.subheader("Grounded Answer")
    st.write(
        "A multi-agent RAG system coordinates a retriever agent, a grader agent, "
        "and a generation agent around a reflection loop that rewrites the query "
        "when documents are not relevant and regenerates when the answer is not "
        "grounded in the retrieved facts."
    )

    st.subheader("Self-Correction Trace")
    for i, log in enumerate(logs, 1):
        st.caption(f"{i}. {log}")

    st.subheader("Source Chunks (simulated)")
    st.caption("No real documents indexed in demo mode.")




def _render_ingest_section() -> None:
    """Document upload / ingest UI."""
    section_header("Ingest Documents", divider=False)
    st.write(
        "Upload **any** `.pdf`, `.txt`, `.md`, or `.docx` file, or paste raw text. "
        "The document will be chunked and indexed into Qdrant for retrieval."
    )

    ingest_text_key = "rag_ingest_text"
    if ingest_text_key not in st.session_state:
        st.session_state[ingest_text_key] = ""

    uploaded = st.file_uploader(
        "Upload document", type=["pdf", "txt", "md", "docx"], key="rag_file_uploader"
    )
    text_area = st.text_area(
        "Or paste text to ingest",
        key=ingest_text_key,
        height=140,
        placeholder="Paste document text here...",
    )

    col_ingest, col_clear = st.columns([1, 1])
    ingest_btn = col_ingest.button("Ingest Document", use_container_width=True, key="rag_ingest")
    if col_clear.button("Clear", use_container_width=True, key="rag_ingest_clear"):
        st.session_state[ingest_text_key] = ""
        st.rerun()

    content_to_ingest = None
    source_name = "upload"
    if uploaded is not None:
        try:
            content_to_ingest = uploaded.read()
            source_name = uploaded.name
        except Exception as exc:  # noqa: BLE001
            st.error(f"Failed to read uploaded file: {exc}")
    elif text_area.strip():
        content_to_ingest = text_area.encode("utf-8")
        source_name = "pasted text"

    if ingest_btn:
        if not content_to_ingest:
            st.warning("Please paste text or upload a document first.")
        else:
            with st.spinner("Chunking and indexing into Qdrant..."):
                try:
                    if parse_uploaded_file is not None:
                        if isinstance(content_to_ingest, bytes):
                            text = parse_uploaded_file(content_to_ingest, source_name)
                        else:
                            text = content_to_ingest
                        chunks = chunk_text(text) if chunk_text else [text]
                        docs = [
                            Document(page_content=c, metadata={"source": source_name, "chunk": i})
                            for i, c in enumerate(chunks)
                        ]
                        retriever = QdrantHybridSearch()
                        retriever.add_documents(docs)
                        st.success(f"Ingested {len(docs)} chunk(s) from '{source_name}' into Qdrant.")
                    else:
                        st.error("Ingestion dependencies not available.")
                except Exception as exc:  # noqa: BLE001
                    st.error("Ingestion failed (Qdrant may not be running).")
                    st.exception(exc)


def _badge(label: str, ok: bool) -> None:
    color = "#2ecc71" if ok else "#e74c3c"
    text = "OK" if ok else "NOT CONFIGURED"
    st.markdown(
        f"<span style='background:{color};color:white;padding:2px 8px;border-radius:4px;"
        f"font-size:0.85em;'>{label}: {text}</span>",
        unsafe_allow_html=True,
    )


def _get_index_stats() -> dict:
    if QdrantHybridSearch is None:
        return {"collection": "multi_agent_rag", "points": 0, "error": "not installed"}
    try:
        retriever = QdrantHybridSearch()
        return retriever.get_index_stats()
    except Exception as exc:  # pragma: no cover
        return {"collection": "multi_agent_rag", "points": 0, "error": str(exc)}


def _clear_index() -> None:
    if QdrantHybridSearch is None:
        return
    try:
        retriever = QdrantHybridSearch()
        retriever.clear_collection()
    except Exception as exc:  # pragma: no cover
        raise exc


def _render_knowledge_base() -> None:
    """Knowledge Base panel showing indexed files and stats."""
    section_header("Knowledge Base", divider=False)
    stats = _get_index_stats()
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Collection", stats.get("collection", "n/a"))
    with c2:
        st.metric("Indexed Chunks", stats.get("points", 0))
    with c3:
        status = "OK" if stats.get("status") == "ok" else "ERROR"
        st.metric("Status", status)

    col_clear, _ = st.columns([1, 3])
    if col_clear.button("Clear / Reset Index", use_container_width=True, key="kb_clear"):
        try:
            _clear_index()
            st.success("Index cleared.")
            st.rerun()
        except Exception as exc:  # noqa: BLE001
            st.error(f"Failed to clear index: {exc}")


def _render_status_badge(demo_mode: bool, web_search_enabled: bool) -> None:
    """Provider-aware status badge (Groq or Gemini + Tavily)."""
    provider = os.getenv("LLM_PROVIDER", "gemini").lower()
    if provider == "groq":
        llm_ok = bool(os.getenv("GROQ_API_KEY"))
        llm_label = "Groq API"
        llm_caption = "GROQ_API_KEY"
    else:
        llm_ok = bool(os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))
        llm_label = "Gemini API"
        llm_caption = "GOOGLE_API_KEY / GEMINI_API_KEY"
    tavily_ok = bool(os.getenv("TAVILY_API_KEY"))

    cols = st.columns(4)
    with cols[0]:
        mode_text = "DEMO MODE" if demo_mode else "LIVE MODE"
        _badge("Pipeline Mode", not demo_mode)
        st.caption(mode_text)
    with cols[1]:
        _badge(llm_label, llm_ok)
        st.caption(llm_caption)
    with cols[2]:
        _badge("Tavily API", tavily_ok)
        st.caption("TAVILY_API_KEY (web fallback)")
    with cols[3]:
        ws_text = "ON" if web_search_enabled else "OFF"
        _badge("Web Fallback", True)
        st.caption(f"Web Search: {ws_text}")


if __name__ == "__main__":
    render()
