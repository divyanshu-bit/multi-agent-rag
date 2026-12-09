import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from src.llm import get_llm
from src.state import GraphState

# Load .env so this module works regardless of import order.
load_dotenv(override=True)

_llm = None
llm = None  # public name for tests to patch


def _get_llm():
    """Lazy LLM factory: returns a cached instance, constructing on first use.
    Provider is chosen by LLM_PROVIDER env var (gemini default, or groq)."""
    global _llm, llm
    if llm is not None:
        return llm
    if _llm is None:
        _llm = get_llm(temperature=0.7)
        llm = _llm
    return _llm


try:
    llm = get_llm(temperature=0.7)
except Exception:  # pragma: no cover - imported without API keys
    llm = None


def _require_llm():
    """Guard: the generation LLM must be available at node execution time.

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

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert assistant. Answer the user question accurately. If documents are provided, ground your answer in them."),
    ("user", "Question: {query}\n\nContext:\n{context}")
])

async def generation_agent_node(state: GraphState) -> GraphState:
    _require_llm()
    query = state.get("optimized_query") or state.get("original_query", "")
    docs = state.get("retrieved_documents", [])
    logs = state.get("execution_logs", [])
    
    context = "\n\n".join([doc.page_content for doc in docs]) if docs else "No specific documents retrieved."
    chain = prompt | _get_llm()
    response = await chain.ainvoke({"query": query, "context": context})
    
    logs.append("Generation Agent: Generated final response.")
    
    content = response.content
    if isinstance(content, list):
        final_text = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    else:
        final_text = str(content)
    
    return {
        "generated_response": final_text,
        "execution_logs": logs
    }
