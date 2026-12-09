import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from src.llm import get_llm
from src.state import GraphState

# Load .env so this module works regardless of import order.
load_dotenv(override=True)

class HallucinationGrade(BaseModel):
    binary_score: str = Field(description="Answer is grounded in the facts, 'yes' or 'no'")

_llm = None
llm = None  # public name for tests to patch
_structured_llm_grader = None
structured_llm_grader = None  # public name for tests to patch


def _get_llm():
    """Lazy LLM factory: builds on first use."""
    global _llm, llm
    if llm is not None:
        return llm
    if _llm is None:
        _llm = get_llm(temperature=0)
        llm = _llm
    return _llm


def _get_structured_grader():
    """Build the structured-output grader lazily."""
    global _structured_llm_grader, structured_llm_grader
    if structured_llm_grader is not None:
        return structured_llm_grader
    if _structured_llm_grader is None:
        _structured_llm_grader = _get_llm().with_structured_output(HallucinationGrade)
    structured_llm_grader = _structured_llm_grader
    return _structured_llm_grader


def _require_grader():
    """Guard: the structured grader must be available at node execution time."""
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

system_prompt = """You are a grader assessing whether an LLM generation is grounded in / supported by a set of retrieved facts.
Give a binary score 'yes' or 'no'. 'Yes' means that the answer is grounded in and supported by the facts."""

hallucination_prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("user", "Set of facts:\n\n{documents}\n\nLLM generation: {generation}")
])

async def hallucination_grader_node(state: GraphState) -> GraphState:
    _require_grader()
    docs = state.get("retrieved_documents", [])
    generation = state.get("generated_response", "")
    logs = state.get("execution_logs", [])
    retries = state.get("hallucination_retries", 0)

    if not docs:
        logs.append("Hallucination Grader: No documents available to ground against.")
        return {
            "is_hallucination_free": False,
            "retry_count": state.get("retry_count", 0) + 1,
            "hallucination_retries": retries + 1,
            "execution_logs": logs
        }
    
    context = "\n\n".join([doc.page_content for doc in docs])
    grader_chain = hallucination_prompt | _get_structured_grader()
    
    res = await grader_chain.ainvoke({"documents": context, "generation": generation})
    is_hallucination_free = (res.binary_score.lower() == "yes")
    
    logs.append(f"Hallucination Grader: Is grounded = {is_hallucination_free}")
    
    return {
        "is_hallucination_free": is_hallucination_free,
        "retry_count": state.get("retry_count", 0) + 1,
        "hallucination_retries": retries + 1,
        "execution_logs": logs
    }
