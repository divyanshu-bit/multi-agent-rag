"""Unit tests for src.retrieval.hybrid_search.

All external calls (Qdrant, HuggingFace embeddings) are mocked so the suite
runs offline without any running infrastructure or API keys.
"""
from __future__ import annotations

from typing import List
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from src.retrieval.hybrid_search import (
    QdrantHybridSearch,
    chunk_text,
    get_qdrant_client,
    reciprocal_rank_fusion,
)


# --------------------------------------------------------------------------- #
# chunk_text
# --------------------------------------------------------------------------- #
def test_chunk_text_empty():
    assert chunk_text("") == []


def test_chunk_text_basic():
    text = "one two three four five six seven eight nine ten"
    chunks = chunk_text(text, chunk_size=20, chunk_overlap=5)
    assert len(chunks) > 1
    assert all(c.strip() for c in chunks)


def test_chunk_text_no_overlap():
    text = "a b c d e f g h i j"
    chunks = chunk_text(text, chunk_size=10, chunk_overlap=0)
    assert len(chunks) > 1


# --------------------------------------------------------------------------- #
# reciprocal_rank_fusion
# --------------------------------------------------------------------------- #
def test_rrf_empty():
    assert reciprocal_rank_fusion([]) == []


def test_rrf_single_list():
    docs = [Document(page_content=f"doc {i}") for i in range(3)]
    result = reciprocal_rank_fusion([docs], k=60)
    assert len(result) == 3
    assert result[0][1] > result[1][1] > result[2][1]


def test_rrf_deduplicates_by_object_identity():
    """The same document object appearing in two lists gets fused scores."""
    shared = Document(page_content="shared doc")
    other = Document(page_content="other doc")
    result = reciprocal_rank_fusion([[shared, other], [shared]], k=60)
    # shared should rank first because it appears in both lists
    assert result[0][0] is shared
    assert result[0][1] > result[1][1]


def test_rrf_merges_separate_docs_with_identical_content():
    """Two distinct Document objects with identical page_content are fused (deduped) into one entry."""
    doc_a = Document(page_content="the same content", metadata={"source": "a.txt", "chunk": 0})
    doc_b = Document(page_content="the same content", metadata={"source": "b.txt", "chunk": 0})
    unique = Document(page_content="unique content", metadata={"source": "c.txt", "chunk": 0})

    result = reciprocal_rank_fusion([[doc_a], [doc_b, unique]], k=60)

    contents = [doc.page_content for doc, _ in result]
    # identical-content docs share a content-based key -> single merged entry
    assert contents.count("the same content") == 1
    assert contents.count("unique content") == 1
    # the merged doc appears in both lists, so it ranks highest
    assert result[0][0].page_content == "the same content"
    assert result[0][1] > result[1][1]


# --------------------------------------------------------------------------- #
# QdrantHybridSearch (mocked client + embeddings)
# --------------------------------------------------------------------------- #
class FakeQdrantClient:
    """Minimal in-memory stand-in for QdrantClient."""

    def __init__(self, *args, **kwargs):
        self.points: List = []
        self.collections = set()

    def get_collections(self):
        class C:
            collections = []

        return C()

    def create_collection(self, collection_name, vectors_config):
        self.collections.add(collection_name)

    def get_collection(self, collection_name):
        class Info:
            points_count = len(self.points) if hasattr(self, "points") else 0

        return Info()

    def upsert(self, collection_name, points):
        self.points.extend(points)

    def scroll(self, collection_name, limit, with_payload, with_vectors):
        points = []
        for p in self.points:
            class Point:
                payload = p.payload if hasattr(p, "payload") else {}
            points.append(Point())
        return (points, None)

    def query_points(self, collection_name, query, limit):
        class Result:
            payload = {"page_content": "mocked hit", "metadata": {}}

        return MagicMock(points=[Result()])

    def delete_collection(self, collection_name):
        self.collections.discard(collection_name)
        self.points = []


def test_qdrant_hybrid_search_init_creates_collection():
    with patch(
        "src.retrieval.hybrid_search.get_qdrant_client",
        return_value=FakeQdrantClient(),
    ), patch(
        "src.retrieval.hybrid_search.HuggingFaceEmbeddings"
    ) as mock_embeddings:
        mock_embeddings.return_value.embed_documents.return_value = [[0.1] * 384]
        mock_embeddings.return_value.embed_query.return_value = [0.1] * 384

        retriever = QdrantHybridSearch(collection_name="test_coll")
        assert "test_coll" in retriever.client.collections


def test_add_documents_and_hybrid_search():
    fake_client = FakeQdrantClient()
    with patch(
        "src.retrieval.hybrid_search.get_qdrant_client",
        return_value=fake_client,
    ), patch(
        "src.retrieval.hybrid_search.HuggingFaceEmbeddings"
    ) as mock_embeddings:
        # embed_documents returns one vector per doc
        mock_embeddings.return_value.embed_documents.return_value = [
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
        ]
        mock_embeddings.return_value.embed_query.return_value = [0.1, 0.2, 0.3]

        retriever = QdrantHybridSearch(vector_size=3, collection_name="test_coll2")
        docs = [
            Document(page_content="hello world", metadata={"source": "a.txt"}),
            Document(page_content="goodbye world", metadata={"source": "b.txt"}),
        ]
        retriever.add_documents(docs)

        # BM25 index should be rebuilt
        assert retriever._bm25 is not None
        assert len(retriever._bm25_docs) == 2

        # hybrid_search should return results
        results = retriever.hybrid_search("hello", k=4)
        assert len(results) > 0


def test_similarity_search_returns_documents():
    fake_client = FakeQdrantClient()
    with patch(
        "src.retrieval.hybrid_search.get_qdrant_client",
        return_value=fake_client,
    ), patch(
        "src.retrieval.hybrid_search.HuggingFaceEmbeddings"
    ) as mock_embeddings:
        mock_embeddings.return_value.embed_query.return_value = [0.1, 0.2, 0.3]
        retriever = QdrantHybridSearch(vector_size=3, collection_name="test_coll3")
        results = retriever.similarity_search("query", k=4)
        assert len(results) == 1
        assert results[0].page_content == "mocked hit"


def test_bm25_search_empty_when_no_docs():
    fake_client = FakeQdrantClient()
    with patch(
        "src.retrieval.hybrid_search.get_qdrant_client",
        return_value=fake_client,
    ), patch(
        "src.retrieval.hybrid_search.HuggingFaceEmbeddings"
    ):
        retriever = QdrantHybridSearch(collection_name="test_coll4")
        results = retriever.bm25_search("anything", k=4)
        assert results == []


def test_get_index_stats():
    fake_client = FakeQdrantClient()
    with patch(
        "src.retrieval.hybrid_search.get_qdrant_client",
        return_value=fake_client,
    ), patch(
        "src.retrieval.hybrid_search.HuggingFaceEmbeddings"
    ):
        retriever = QdrantHybridSearch(collection_name="test_coll5")
        stats = retriever.get_index_stats()
        assert stats["collection"] == "test_coll5"
        assert "status" in stats


def test_clear_collection():
    fake_client = FakeQdrantClient()
    with patch(
        "src.retrieval.hybrid_search.get_qdrant_client",
        return_value=fake_client,
    ), patch(
        "src.retrieval.hybrid_search.HuggingFaceEmbeddings"
    ):
        retriever = QdrantHybridSearch(collection_name="test_coll6")
        retriever.clear_collection()
        assert "test_coll6" in fake_client.collections
        assert retriever._bm25 is None


def test_get_qdrant_client_returns_client():
    client = get_qdrant_client()
    assert client is not None


def test_parse_uploaded_file_empty_pdf_raises_value_error():
    """A scanned/image-only PDF (no selectable text) raises a clear ValueError."""
    import io

    import pypdf

    from src.retrieval.hybrid_search import parse_uploaded_file

    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=72, height=72)
    buf = io.BytesIO()
    writer.write(buf)
    buf.seek(0)

    with pytest.raises(ValueError, match="No selectable text found in PDF"):
        parse_uploaded_file(buf.read(), "scanned.pdf")
