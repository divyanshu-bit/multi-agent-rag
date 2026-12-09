from typing import List, Optional, TypedDict
from langchain_core.documents import Document
from pydantic import BaseModel

class DocumentChunk(BaseModel):
    chunk_id: str
    content: str
    source: str
    relevance_score: float = 0.0

class GraphState(TypedDict):
    original_query: str
    optimized_query: str
    retrieved_documents: List[Document]  # LangChain Document (page_content)
    generated_response: Optional[str]
    is_context_relevant: bool
    is_hallucination_free: bool
    retry_count: int
    relevance_retries: int
    hallucination_retries: int
    web_search_used: bool
    fallback_mode: bool
    web_search_enabled: bool
    execution_logs: List[str]
