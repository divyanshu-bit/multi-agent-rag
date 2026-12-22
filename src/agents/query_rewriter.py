import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import AIMessage
from src.llm import get_llm
from src.state import GraphState

# Load .env so this module works regardless of import order.
load_dotenv(override=True)

_llm = None
llm = None  # public name for tests to patch


def _get_llm():
    """Lazy LLM factory: returns a cached instance, constructing on first use.
    Provider is chosen by LLM_PROVIDER env var (gemini default, or groq).
    Falls back to building a fresh client if module-level ``llm`` is None
    (e.g. imported without API keys). Tests that patch module-level
    ``llm`` continue to work because a non-None patched value is returned as-is."""
    global _llm, llm
    if llm is not None:
        return llm
    if _llm is None:
        _llm = get_llm(temperature=0)
        llm = _llm
    return _llm


def _require_llm():
    """Guard: the query rewriter LLM must be available at node execution time.

    Raises a clear, actionable error instead of a confusing client exception
    when the configured provider's API key is missing.
    """
    provider = os.getenv("LLM_PROVIDER", "gemini").lower()
    if provider == "groq":
        if not os.environ.get("GROQ_API_KEY"):
            raise RuntimeError(
                "Groq provider selected but GROQ_API_KEY is not set. "
                "Get a free key at https://console.groq.com and add it to .env, "
                "or set LLM_PROVIDER=gemini with GOOGLE_API_KEY."
            )
    else:
        if not os.environ.get("GOOGLE_API_KEY") and not os.environ.get("GEMINI_API_KEY"):
            raise RuntimeError(
                "Gemini provider selected but GOOGLE_API_KEY is not set. "
                "Add it to .env or set LLM_PROVIDER=groq with GROQ_API_KEY."
            )

query_rewriter_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a query rewriter. Given a user question, rewrite it into a "
     "clearer, more retrieval-friendly version for vector search. "
     "Return only the rewritten query, no explanation."),
    ("user", "Original question: {query}"),
])


async def query_rewriter_node(state: GraphState) -> GraphState:
    """Rewrite the user query into an optimized form for retrieval.

    Increments ``retry_count`` so the conditional edges in ``graph.py`` can
    bound the self-correction loop.
    """
    _require_llm()
    # Use optimized_query if already set (re-write from hallucination loop),
    # otherwise fall back to original_query (first pass from relevance loop).
    query = state.get("optimized_query") or state.get("original_query", "")
    logs = state.get("execution_logs", [])
    retries = state.get("relevance_retries", 0)

    chain = query_rewriter_prompt | _get_llm()
    response = await chain.ainvoke({"query": query})

    content = response.content
    if isinstance(content, list):
        optimized = "".join(
            b.get("text", "") if isinstance(b, dict) else str(b) for b in content
        )
    else:
        optimized = str(content)
    optimized = optimized.strip()
    if not optimized:
        optimized = query

    logs.append(
        f"Query Rewriter: '{query}' -> '{optimized}' (retry {retries + 1})"
    )

    # Only count rewrites that come from the relevance loop
    # (grade_documents -> query_rewriter when is_context_relevant is False).
    # Rewrites from the hallucination loop leave relevance_retries unchanged.
    relevance_retries = retries + 1 if not state.get("is_context_relevant", False) else retries

    return {
        "optimized_query": optimized,
        "execution_logs": logs,
        "retry_count": state.get("retry_count", 0) + 1,
        "relevance_retries": relevance_retries,
    }
