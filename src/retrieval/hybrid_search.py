import asyncio
import hashlib
import os
import uuid
from typing import List, Optional, Tuple

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, PointStruct, VectorParams
from rank_bm25 import BM25Okapi

try:
    import cohere
except Exception:  # pragma: no cover - cohere optional
    cohere = None  # type: ignore[assignment]


# --------------------------------------------------------------------------- #
# Document parsers (PDF / TXT / MD / DOCX)
# --------------------------------------------------------------------------- #
def parse_uploaded_file(file_bytes: bytes, filename: str) -> str:
    """Extract text from an uploaded file based on its extension."""
    ext = os.path.splitext(filename)[1].lower()

    if ext == ".pdf":
        import pypdf

        reader = pypdf.PdfReader(__import__("io").BytesIO(file_bytes))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        if not text.strip():
            raise ValueError("No selectable text found in PDF (it may be scanned/image-only).")
        return text

    if ext == ".docx":
        import docx

        doc = docx.Document(__import__("io").BytesIO(file_bytes))
        return "\n".join(p.text for p in doc.paragraphs)

    # .txt, .md, or anything else -> treat as plain text
    return file_bytes.decode("utf-8", errors="replace")


def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 100) -> List[str]:
    """Simple recursive character text chunking (no external dep needed)."""
    if not text:
        return []
    separators = ["\n\n", "\n", " ", ""]
    chunks: List[str] = []
    stack = [text]
    for sep in separators:
        new_stack: List[str] = []
        for piece in stack:
            if len(piece) <= chunk_size:
                new_stack.append(piece)
            else:
                parts = piece.split(sep)
                current = ""
                for part in parts:
                    candidate = (current + sep + part) if current else part
                    if len(candidate) > chunk_size and current:
                        new_stack.append(current)
                        current = part
                    else:
                        current = candidate
                if current:
                    new_stack.append(current)
        stack = new_stack

    # Apply overlap by merging tail of previous chunk into head of next
    if chunk_overlap > 0 and len(stack) > 1:
        overlapped: List[str] = [stack[0]]
        for i in range(1, len(stack)):
            prev = overlapped[-1]
            tail = prev[-chunk_overlap:] if len(prev) > chunk_overlap else prev
            overlapped.append(tail + stack[i])
        stack = overlapped

    return [c for c in stack if c.strip()]


# --------------------------------------------------------------------------- #
# Qdrant client factory (server first, local persistent fallback)
# --------------------------------------------------------------------------- #
def get_qdrant_client() -> QdrantClient:
    """Connect to a running Qdrant server at localhost:6333 if available,
    otherwise fall back to a local persistent storage at ./qdrant_local,
    and finally to an in-memory store if the local folder is locked by
    another process (e.g. the API server already holds it)."""
    # 1. Try Qdrant server (shared, multi-process safe).
    try:
        client = QdrantClient(host="localhost", port=6333)
        client.get_collections()  # will raise if server not reachable
        return client
    except Exception:
        pass

    # 2. Try local persistent storage (single-process only).
    local_path = os.path.join(os.getcwd(), "qdrant_local")
    os.makedirs(local_path, exist_ok=True)
    try:
        return QdrantClient(path=local_path)
    except (PermissionError, RuntimeError, OSError):
        # Local folder is locked by another process. Fall back to in-memory
        # storage so this process can still run independently.
        return QdrantClient(":memory:")


# --------------------------------------------------------------------------- #
# Reciprocal Rank Fusion (RRF)
# --------------------------------------------------------------------------- #
def reciprocal_rank_fusion(
    ranked_lists: List[List[Document]], k: int = 60
) -> List[Tuple[Document, float]]:
    """Combine multiple ranked document lists using RRF.

    Returns list of (document, rrf_score) sorted by score descending.
    """
    scores: dict = {}  # content-based key -> [doc, score]

    for ranked_list in ranked_lists:
        for rank, doc in enumerate(ranked_list):
            doc_id = hashlib.md5(doc.page_content.strip().encode("utf-8")).hexdigest()
            if doc_id not in scores:
                scores[doc_id] = [doc, 0.0]
            scores[doc_id][1] += 1.0 / (k + rank + 1)

    sorted_items = sorted(scores.values(), key=lambda x: x[1], reverse=True)
    return [(doc, score) for doc, score in sorted_items]


# --------------------------------------------------------------------------- #
# Hybrid Search Retriever
# --------------------------------------------------------------------------- #
class QdrantHybridSearch:
    """Hybrid retriever: Dense vector (Qdrant) + Sparse BM25 (rank_bm25)
    fused with Reciprocal Rank Fusion, optional Cohere reranking.

    Connects to Qdrant server at localhost:6333 when available, otherwise
    falls back to a local persistent Qdrant store at ./qdrant_local.
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 6333,
        collection_name: str = "multi_agent_rag",
        vector_size: int = 384,
        top_k: int = 4,
        enable_rerank: bool = False,
    ):
        self.host = host
        self.port = port
        self.collection_name = collection_name
        self.vector_size = vector_size
        self.top_k = top_k
        self.enable_rerank = enable_rerank

        self.client = get_qdrant_client()
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self._ensure_collection()

        # BM25 index (rebuilt on every add_documents call)
        self._bm25_docs: List[Document] = []
        self._bm25: Optional[BM25Okapi] = None

        # Optional Cohere reranker
        self._reranker = None
        if enable_rerank and cohere:
            api_key = os.getenv("COHERE_API_KEY")
            if api_key:
                try:
                    self._reranker = cohere.Client(api_key)
                except Exception:
                    self._reranker = None

    # ------------------------------------------------------------------ #
    # Collection management
    # ------------------------------------------------------------------ #
    def _ensure_collection(self) -> None:
        collections = [c.name for c in self.client.get_collections().collections]
        if self.collection_name not in collections:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.vector_size, distance=Distance.COSINE
                ),
            )

    # ------------------------------------------------------------------ #
    # Ingestion
    # ------------------------------------------------------------------ #
    def add_documents(self, documents: List[Document]) -> None:
        """Embed and index documents into Qdrant, and rebuild BM25 index."""
        if not documents:
            return

        texts = [doc.page_content for doc in documents]
        vectors = self.embeddings.embed_documents(texts)

        points = [
            PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload={
                    "page_content": doc.page_content,
                    "metadata": doc.metadata,
                },
            )
            for doc, vector in zip(documents, vectors)
        ]

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
        )

        # Rebuild BM25 over all indexed docs
        self._rebuild_bm25()

    def _rebuild_bm25(self) -> None:
        """Fetch all points from Qdrant and rebuild the BM25 index."""
        try:
            scroll_result = self.client.scroll(
                collection_name=self.collection_name,
                limit=10000,
                with_payload=True,
                with_vectors=False,
            )
            points = scroll_result[0]
        except Exception:
            points = []

        docs: List[Document] = []
        for point in points:
            payload = point.payload or {}
            content = payload.get("page_content", "")
            metadata = payload.get("metadata", {})
            if content:
                docs.append(Document(page_content=content, metadata=metadata))

        self._bm25_docs = docs
        if docs:
            tokenized = [d.page_content.lower().split() for d in docs]
            self._bm25 = BM25Okapi(tokenized)
        else:
            self._bm25 = None

    # ------------------------------------------------------------------ #
    # Search
    # ------------------------------------------------------------------ #
    def similarity_search(self, query: str, k: int = 4) -> List[Document]:
        """Dense vector similarity search."""
        query_vector = self.embeddings.embed_query(query)
        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=k,
        ).points

        documents: List[Document] = []
        for res in results:
            payload = res.payload or {}
            page_content = payload.get("page_content", "")
            metadata = payload.get("metadata", {})
            documents.append(Document(page_content=page_content, metadata=metadata))
        return documents

    def bm25_search(self, query: str, k: int = 4) -> List[Document]:
        """Sparse keyword search using BM25 over indexed documents."""
        if not self._bm25 or not self._bm25_docs:
            return []

        tokenized_query = query.lower().split()
        scores = self._bm25.get_scores(tokenized_query)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[
            :k
        ]
        return [self._bm25_docs[i] for i in top_indices if scores[i] > 0]

    def hybrid_search(self, query: str, k: int = 4) -> List[Document]:
        """Dense + BM25 fused with Reciprocal Rank Fusion, optional rerank."""
        dense_docs = self.similarity_search(query, k=k * 2)
        sparse_docs = self.bm25_search(query, k=k * 2)

        fused = reciprocal_rank_fusion([dense_docs, sparse_docs], k=60)
        fused_docs = [doc for doc, _ in fused][:k]

        if self._reranker and fused_docs:
            texts = [doc.page_content for doc in fused_docs]
            results = self._reranker.rerank(
                model="rerank-english-v3.0",
                query=query,
                documents=texts,
                top_n=k,
            )
            reranked: List[Document] = []
            for result in results.results:
                idx = result.index
                doc = fused_docs[idx]
                doc.metadata = {
                    **doc.metadata,
                    "rerank_score": result.relevance_score,
                }
                reranked.append(doc)
            return reranked

        return fused_docs

    async def asimilarity_search(self, query: str, k: int = 4) -> List[Document]:
        return await asyncio.to_thread(self.similarity_search, query, k)

    async def ahybrid_search(self, query: str, k: int = 4) -> List[Document]:
        return await asyncio.to_thread(self.hybrid_search, query, k)

    def get_index_stats(self) -> dict:
        """Return number of indexed documents and collection name."""
        try:
            info = self.client.get_collection(self.collection_name)
            return {
                "collection": self.collection_name,
                "points": info.points_count,
                "status": "ok",
            }
        except Exception as exc:  # pragma: no cover
            return {"collection": self.collection_name, "points": 0, "error": str(exc)}

    def clear_collection(self) -> None:
        """Delete all points from the collection (reset index)."""
        try:
            self.client.delete_collection(collection_name=self.collection_name)
        except Exception:
            pass
        self._ensure_collection()
        self._bm25_docs = []
        self._bm25 = None