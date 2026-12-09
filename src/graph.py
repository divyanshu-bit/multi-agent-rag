from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from src.state import GraphState
from src.retrieval.hybrid_search import QdrantHybridSearch
from src.agents.generation import generation_agent_node
from src.agents.doc_grader import doc_grader_node
from src.agents.hallucination import hallucination_grader_node
from src.agents.query_rewriter import query_rewriter_node
from src.agents.web_search import web_search_node
MAX_RETRIES = 3


def get_retriever() -> QdrantHybridSearch:
    """Build the Qdrant retriever lazily so importing this module does not
    require a running Qdrant server."""
    return QdrantHybridSearch()

async def retrieve_node(state: GraphState) -> GraphState:
    query = state.get("optimized_query") or state.get("original_query", "")
    logs = state.get("execution_logs", [])
    
    # Await async similarity search wrapper
    retriever = get_retriever()
    docs = await retriever.ahybrid_search(query, k=4)
    logs.append(f"Retriever Node: Fetched {len(docs)} document(s) via hybrid search.")
    
    return {
        "retrieved_documents": docs,
        "execution_logs": logs
    }

async def fallback_node(state: GraphState) -> GraphState:
    """Best-effort terminal node when the reflection loop exhausts retries."""
    logs = state.get("execution_logs", [])
    logs.append(
        "Fallback Node: Max retries exhausted; returning best-effort response."
    )
    return {
        "fallback_mode": True,
        "generated_response": state.get("generated_response")
        or "I'm unable to provide a confident answer at this time.",
        "execution_logs": logs,
    }


def route_after_grade(state: GraphState) -> str:
    retries = state.get("relevance_retries", 0)
    web_search_enabled = state.get("web_search_enabled", True)
    web_search_used = state.get("web_search_used", False)
    if not state.get("is_context_relevant", False) and retries < MAX_RETRIES:
        return "query_rewriter"
    if not state.get("is_context_relevant", False) and retries >= MAX_RETRIES:
        if web_search_enabled and not web_search_used:
            return "web_search"
        return "fallback"
    return "generate"


def route_after_hallucination(state: GraphState) -> str:
    retries = state.get("hallucination_retries", 0)
    if state.get("is_hallucination_free", False):
        return END
    if retries < MAX_RETRIES:
        return "query_rewriter"
    return "fallback"


# Build StateGraph workflow
workflow = StateGraph(GraphState)

workflow.add_node("retrieve", retrieve_node)
workflow.add_node("grade_documents", doc_grader_node)
workflow.add_node("query_rewriter", query_rewriter_node)
workflow.add_node("generate", generation_agent_node)
workflow.add_node("hallucination_grader", hallucination_grader_node)
workflow.add_node("web_search", web_search_node)
workflow.add_node("fallback", fallback_node)

workflow.set_entry_point("retrieve")
workflow.add_edge("retrieve", "grade_documents")
workflow.add_conditional_edges(
    "grade_documents",
    route_after_grade,
    {
        "query_rewriter": "query_rewriter",
        "generate": "generate",
        "web_search": "web_search",
        "fallback": "fallback",
    },
)
workflow.add_edge("query_rewriter", "retrieve")
def route_after_web_search(state: GraphState) -> str:
    """Empty web results → fallback (no wasted generation). Non-empty results
    go to doc grading before generation, mirroring local retrieval."""
    if not state.get("retrieved_documents"):
        return "fallback"
    return "grade_documents"


workflow.add_conditional_edges(
    "web_search",
    route_after_web_search,
    {
        "fallback": "fallback",
        "grade_documents": "grade_documents",
    },
)
workflow.add_edge("generate", "hallucination_grader")
workflow.add_conditional_edges(
    "hallucination_grader",
    route_after_hallucination,
    {
        "query_rewriter": "query_rewriter",
        "fallback": "fallback",
        END: END,
    },
)
workflow.add_edge("fallback", END)

app = workflow.compile(checkpointer=MemorySaver())