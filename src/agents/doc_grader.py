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
llm = None  # public name for tests to patch
_structured_llm_grader = None
structured_llm_grader = None  # public name for tests to patch


def _get_llm():
    """Lazy LLM factory: builds on first use, surfaces the real exception if
    the provider's API key is missing or misconfigured."""
    global _llm, llm
    if llm is not None:
        return llm  # tests patched this directly
    if _llm is None:
        _llm = get_llm(temperature=0)
        llm = _llm
    return _llm


def _get_structured_grader():
    """Build the structured-output grader lazily so import-time failures
    don't silently produce ``None``. Falls back to a text-parsing chain if
    ``with_structured_output`` is not supported by the provider (e.g. Groq)."""
    global _structured_llm_grader, structured_llm_grader
    if structured_llm_grader is not None:
        return structured_llm_grader  # tests patched this directly
    if _structured_llm_grader is None:
        llm_inst = _get_llm()
        try:
            _structured_llm_grader = llm_inst.with_structured_output(DocGrade)
        except Exception:
            # Fallback: simple text chain that parses 'yes'/'no' from the LLM output.
            # NOTE: grader_chain = doc_grader_prompt | _get_structured_grader() in
            # doc_grader_node already applies the prompt, so the fallback chain must
            # NOT re-apply doc_grader_prompt — it receives the already-formatted
            # prompt value and calls the LLM on it directly.
            from langchain_core.output_parsers import StrOutputParser
            fallback_chain = llm_inst | StrOutputParser()

            class _FallbackGrade:
                def __init__(self, text: str):
                    self.binary_score = "yes" if text.strip().lower().startswith("yes") else "no"

            def _invoke(inputs):
                text = fallback_chain.invoke(inputs)
                return _FallbackGrade(text)

            async def _ainvoke(prompt_value, config=None):
                text = await fallback_chain.ainvoke(prompt_value, config=config)
                return _FallbackGrade(text)

            _structured_llm_grader = type(
                "_FallbackGrader", (), {"invoke": staticmethod(_invoke), "ainvoke": staticmethod(_ainvoke)}
            )()
    structured_llm_grader = _structured_llm_grader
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

    # Log any exceptions raised by individual grading tasks.
    for doc, res in zip(docs, results):
        if isinstance(res, Exception):
            logs.append(f"Doc Grader: exception grading doc '{doc.page_content[:50]}...': {res}")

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
