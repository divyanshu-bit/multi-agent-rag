import uuid
from typing import AsyncGenerator, Dict, Any
from src.graph import app
from src.state import GraphState

async def run_rag_pipeline(user_query: str, thread_id: str = None, web_search_enabled: bool = True) -> Dict[str, Any]:
    """
    Executes the multi-agent graph for a given user query.
    """
    session_id = thread_id or str(uuid.uuid4())
    config = {"configurable": {"thread_id": session_id}}
    
    initial_state: GraphState = {
        "original_query": user_query,
        "optimized_query": user_query,
        "retrieved_documents": [],
        "generated_response": None,
        "is_context_relevant": False,
        "is_hallucination_free": False,
        "retry_count": 0,
        "relevance_retries": 0,
        "hallucination_retries": 0,
        "web_search_used": False,
        "fallback_mode": False,
        "web_search_enabled": web_search_enabled,
        "execution_logs": [f"Session initialized with Thread ID: {session_id}"]
    }
    
    final_state = await app.ainvoke(initial_state, config=config)
    return final_state

async def stream_rag_pipeline(user_query: str, thread_id: str = None, web_search_enabled: bool = True) -> AsyncGenerator[Dict[str, Any], None]:
    """
    Streams node execution states in real-time for Server-Sent Events (SSE).
    """
    session_id = thread_id or str(uuid.uuid4())
    config = {"configurable": {"thread_id": session_id}}
    
    initial_state: GraphState = {
        "original_query": user_query,
        "optimized_query": user_query,
        "retrieved_documents": [],
        "generated_response": None,
        "is_context_relevant": False,
        "is_hallucination_free": False,
        "retry_count": 0,
        "relevance_retries": 0,
        "hallucination_retries": 0,
        "web_search_used": False,
        "fallback_mode": False,
        "web_search_enabled": web_search_enabled,
        "execution_logs": []
    }

    async for event in app.astream(initial_state, config=config):
        yield event