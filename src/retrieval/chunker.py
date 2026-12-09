from typing import List

from langchain_core.documents import Document

from src.retrieval.hybrid_search import chunk_text


class SemanticChunker:
    """
    Splits raw text and documents into semantically coherent passages.

    Delegates to the shared ``chunk_text`` implementation in
    ``src.retrieval.hybrid_search`` so there is a single chunking code path.
    """

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 100):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """Splits a list of LangChain Document objects into smaller text chunks."""
        result: List[Document] = []
        for doc in documents:
            chunks = chunk_text(
                doc.page_content,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )
            for i, c in enumerate(chunks):
                result.append(
                    Document(
                        page_content=c,
                        metadata={**doc.metadata, "chunk": i},
                    )
                )
        return result

    def chunk_text(self, text: str, metadata: dict = None) -> List[Document]:
        """Splits raw text strings into chunked Document objects."""
        chunks = chunk_text(
            text, chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap
        )
        return [
            Document(page_content=c, metadata={**(metadata or {}), "chunk": i})
            for i, c in enumerate(chunks)
        ]