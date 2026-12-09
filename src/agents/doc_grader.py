import os
import asyncio
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from src.llm import get_llm
from src.state import GraphState

# Load .env so this module works regardless of import order.
load_dotenv(override=True)

class DocGrade(BaseModel):
    binary_score: str = Field(description="Document is relevant to the query, 'yes' or 'no'")

_llm = None
_structured_llm_grader = None


def _get_llm():
    """Lazy LLM factory: builds on first use, surfaces the real exception if
    the provider's API key is missing or misconfigured."""
    global _llm
    if _llm is None:
        _llm = get_llm(temperature=0)
    return _llm


def _get_structured_grader():
    """Build the structured-output grader lazily so import-time failures
    don't silently produce ``None``."""
    global _structured_llm_grader
    if _structured_llm_grader is None:
        _structured_llm_grader = _get_llm().with_structured_output(DocGrade)
    return _structured_llm_grader


def _require_grader():
    """Guard: the structured grader must be available at node execution time.

    Raises the underlying exception (missing API key, bad model name, etc.)
    instead of hiding it behind a generic ``None`` check.
    """
    try:
        _get_structured_grader()
    except Exception as exc:
        provider = os.getenv("LLM_PROVIDER", "gemini").lower()
        if provider == "groq":
            raise RuntimeError(
                "Groq provider selected but GROQ_API_KEY is not set or invalid. "
                "Get a free key at https://console.groq.com and add it to .env, "
                f"or set LLM_PROVIDER=gemini with GOOGLE_API_KEY. Underlying error: {exc}"
            ) from exc
        raise RuntimeError(
            "Gemini provider selected but GOOGLE_API_KEY is not set or invalid. "
            "Add it to .env or set LLM_PROVIDER=groq with GROQ_API_KEY. "
            f"Underlying error: {exc}"
        ) from exc

doc_grader_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a grader assessing relevance of a retrieved document to a user question. Give a binary score 'yes' or 'no'."),
    ("user", "Retrieved document:\n\n{document}\n\nUser question: {question}")
])

async def doc_grader_node(state: GraphState) -> GraphState:
    _require_grader()
    query = state.get("optimized_query") or state.get("original_query", "")
    docs = state.get("retrieved_documents", [])
    logs = state.get("execution_logs", [])
    
    if not docs:
        logs.append("Doc Grader: 0/0 documents deemed relevant.")
        return {
            "retrieved_documents": [],
            "is_context_relevant": False,
            "execution_logs": logs
        }
    
    grader_chain = doc_grader_prompt | _get_structured_grader()
    tasks = [grader_chain.ainvoke({"document": doc.page_content, "question": query}) for doc in docs]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    
    relevant_docs = []
    for doc, res in zip(docs, results):
        if not isinstance(res, Exception) and hasattr(res, "binary_score") and res.binary_score.lower() == "yes":
            relevant_docs.append(doc)
            
    is_relevant = len(relevant_docs) > 0
    logs.append(f"Doc Grader: {len(relevant_docs)}/{len(docs)} documents deemed relevant.")
    
    return {
        "retrieved_documents": relevant_docs if is_relevant else docs,
        "is_context_relevant": is_relevant,
        "execution_logs": logs
    }
