"""Unit tests for the multi-agent RAG reflection loop.

All external calls (Qdrant, Gemini LLM) are mocked so the suite runs offline
without any running infrastructure or API keys.
"""
from __future__ import annotations

from typing import List
from unittest.mock import patch

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from src.state import GraphState
from src.graph import (
    retrieve_node,
    fallback_node,
    route_after_grade,
    route_after_hallucination,
    MAX_RETRIES,
    END,
    app,
)
from src.agents.query_rewriter import query_rewriter_node
from src.agents.doc_grader import doc_grader_node, DocGrade
from src.agents.generation import generation_agent_node
from src.agents.hallucination import hallucination_grader_node, HallucinationGrade


# --------------------------------------------------------------------------- #
# Fake chain: stands in for ``prompt | llm`` / ``prompt | structured_llm_grader``
# --------------------------------------------------------------------------- #
class FakeChain:
    def __init__(self, output):
        self.output = output

    def __call__(self, input, config=None):
        return self.output

    def invoke(self, input, config=None):
        return self.output

    async def ainvoke(self, input, config=None):
        return self.output


def make_doc(content: str, source: str = "test") -> Document:
    return Document(page_content=content, metadata={"source": source})


def base_state(extra=None) -> GraphState:
    state: GraphState = {
        "original_query": "What is a multi-agent RAG system?",
        "optimized_query": "What is a multi-agent RAG system?",
        "retrieved_documents": [],
        "generated_response": None,
        "is_context_relevant": False,
        "is_hallucination_free": False,

        "retry_count": 0,
        "fallback_mode": False,
        "web_search_enabled": True,
        "execution_logs": [],
    }
    if extra:
        state.update(extra)
    return state


# --------------------------------------------------------------------------- #
# Node-level tests
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_query_rewriter_node():
    with patch(
        "src.agents.query_rewriter.llm",
        FakeChain(AIMessage(content="multi-agent RAG architecture")),
    ):
        result = await query_rewriter_node(base_state())
    assert result["optimized_query"] == "multi-agent RAG architecture"
    assert result["retry_count"] == 1
    assert any("Query Rewriter" in log for log in result["execution_logs"])


@pytest.mark.asyncio
async def test_query_rewriter_node_empty_llm_output_falls_back_to_original():
    with patch(
        "src.agents.query_rewriter.llm",
        FakeChain(AIMessage(content="")),
    ):
        result = await query_rewriter_node(base_state())
    assert result["optimized_query"] == "What is a multi-agent RAG system?"
    assert result["retry_count"] == 1


@pytest.mark.asyncio
async def test_doc_grader_node_no_documents():
    result = await doc_grader_node(base_state())
    assert result["is_context_relevant"] is False
    assert result["retrieved_documents"] == []
    assert any("Doc Grader: 0/0" in log for log in result["execution_logs"])


@pytest.mark.asyncio
async def test_doc_grader_node_relevant():
    docs = [make_doc("the capital of France is Paris")]
    with patch(
        "src.agents.doc_grader.structured_llm_grader",
        FakeChain(DocGrade(binary_score="yes")),
    ):
        result = await doc_grader_node(
            base_state({"retrieved_documents": docs})
        )
    assert result["is_context_relevant"] is True
    assert len(result["retrieved_documents"]) == 1


@pytest.mark.asyncio
async def test_doc_grader_node_not_relevant_keeps_docs():
    docs = [make_doc("unrelated text")]
    with patch(
        "src.agents.doc_grader.structured_llm_grader",
        FakeChain(DocGrade(binary_score="no")),
    ):
        result = await doc_grader_node(
            base_state({"retrieved_documents": docs})
        )
    assert result["is_context_relevant"] is False
    # When nothing is relevant, the original docs are kept.
    assert len(result["retrieved_documents"]) == 1


@pytest.mark.asyncio
async def test_generation_agent_node():
    with patch(
        "src.agents.generation.llm",
        FakeChain(AIMessage(content="A multi-agent RAG system coordinates agents.")),
    ):
        result = await generation_agent_node(
            base_state({"retrieved_documents": [make_doc("context here")]})
        )
    assert result["generated_response"] == "A multi-agent RAG system coordinates agents."
    assert any("Generation Agent" in log for log in result["execution_logs"])


@pytest.mark.asyncio
async def test_hallucination_grader_node_grounded():
    docs = [make_doc("a multi-agent RAG coordinates agents")]
    with patch(
        "src.agents.hallucination.structured_llm_grader",
        FakeChain(HallucinationGrade(binary_score="yes")),
    ):
        result = await hallucination_grader_node(
            base_state({
                "retrieved_documents": docs,
                "generated_response": "A multi-agent RAG coordinates agents.",
            })
        )
    assert result["is_hallucination_free"] is True


@pytest.mark.asyncio
async def test_hallucination_grader_node_not_grounded_increments_retry():
    docs = [make_doc("unrelated")]
    with patch(
        "src.agents.hallucination.structured_llm_grader",
        FakeChain(HallucinationGrade(binary_score="no")),
    ):
        result = await hallucination_grader_node(
            base_state({
                "retrieved_documents": docs,
                "generated_response": "something else",
                "retry_count": 0,
            })
        )
    assert result["is_hallucination_free"] is False
    assert result["retry_count"] == 1


@pytest.mark.asyncio
async def test_fallback_node():
    result = await fallback_node(
        base_state({"generated_response": "partial", "retry_count": 3})
    )
    assert result["fallback_mode"] is True
    assert result["generated_response"] == "partial"
    assert any("Fallback Node" in log for log in result["execution_logs"])


@pytest.mark.asyncio
async def test_fallback_node_no_response_uses_default():
    result = await fallback_node(base_state({"retry_count": 3}))
    assert result["fallback_mode"] is True
    assert "unable to provide a confident answer" in result["generated_response"]


# --------------------------------------------------------------------------- #
# Conditional routing tests
# --------------------------------------------------------------------------- #
def test_route_after_grade_rewrite_when_not_relevant():
    assert (
        route_after_grade(
            base_state({"is_context_relevant": False, "retry_count": 0})
        )
        == "query_rewriter"
    )


def test_route_after_grade_generate_when_relevant():
    assert (
        route_after_grade(
            base_state({"is_context_relevant": True, "retry_count": 0})
        )
        == "generate"
    )


def test_route_after_grade_websearch_when_exhausted():
    assert (
        route_after_grade(
            base_state(
                {
                    "is_context_relevant": False,
                    "retry_count": MAX_RETRIES,
                    "relevance_retries": MAX_RETRIES,
                    "web_search_used": False,
                }
            )
        )
        == "web_search"
    )


def test_route_after_hallucination_rewrite_when_not_grounded():
    assert (
        route_after_hallucination(
            base_state({"is_hallucination_free": False, "retry_count": 0})
        )
        == "query_rewriter"
    )


def test_route_after_hallucination_end_when_grounded():
    assert (
        route_after_hallucination(
            base_state({"is_hallucination_free": True, "retry_count": 0})
        )
        == END
    )


def test_route_after_hallucination_fallback_when_exhausted():
    assert (
        route_after_hallucination(
            base_state(
                {
                    "is_hallucination_free": False,
                    "retry_count": MAX_RETRIES,
                    "hallucination_retries": MAX_RETRIES,
                }
            )
        )
        == "fallback"
    )


# --------------------------------------------------------------------------- #
# End-to-end graph tests (mocked retriever + LLM)
# --------------------------------------------------------------------------- #
class FakeRetriever:
    def __init__(self, docs: List[Document]):
        self.docs = docs

    async def asimilarity_search(self, query: str, k: int = 4) -> List[Document]:
        return self.docs

    async def ahybrid_search(self, query: str, k: int = 4) -> List[Document]:
        return self.docs


@pytest.mark.asyncio
async def test_graph_happy_path_no_loop(monkeypatch):
    """Relevant docs + grounded answer -> generate once, end, no fallback."""
    docs = [make_doc("a multi-agent RAG coordinates multiple agents")]

    monkeypatch.setattr(
        "src.graph.get_retriever", lambda: FakeRetriever(docs)
    )
    with patch(
        "src.agents.doc_grader.structured_llm_grader",
        FakeChain(DocGrade(binary_score="yes")),
    ), patch(
        "src.agents.generation.llm",
        FakeChain(AIMessage(content="It coordinates multiple agents.")),
    ), patch(
        "src.agents.hallucination.structured_llm_grader",
        FakeChain(HallucinationGrade(binary_score="yes")),
    ):
        final = await app.ainvoke(
            base_state({"retrieved_documents": []}),
            config={"configurable": {"thread_id": "t1"}},
        )

    assert final["fallback_mode"] is False
    assert final["generated_response"] == "It coordinates multiple agents."
    assert final["is_context_relevant"] is True
    assert final["is_hallucination_free"] is True


@pytest.mark.asyncio
async def test_graph_rewrite_loop_then_succeed(monkeypatch):
    """Not relevant twice, then relevant + grounded -> no fallback."""
    call_count = {"n": 0}

    def dynamic_retriever():
        call_count["n"] += 1
        if call_count["n"] <= 2:
            return FakeRetriever([])
        return FakeRetriever([make_doc("a multi-agent RAG coordinates agents")])

    monkeypatch.setattr("src.graph.get_retriever", dynamic_retriever)

    with patch(
        "src.agents.doc_grader.structured_llm_grader",
        FakeChain(DocGrade(binary_score="yes")),
    ), patch(
        "src.agents.generation.llm",
        FakeChain(AIMessage(content="coordinated answer")),
    ), patch(
        "src.agents.hallucination.structured_llm_grader",
        FakeChain(HallucinationGrade(binary_score="yes")),
    ), patch(
        "src.agents.query_rewriter.llm",
        FakeChain(AIMessage(content="rewritten query")),
    ):
        final = await app.ainvoke(
            base_state(),
            config={"configurable": {"thread_id": "t2"}},
        )

    assert final["fallback_mode"] is False
    assert final["is_context_relevant"] is True
    assert call_count["n"] == 3


@pytest.mark.asyncio
async def test_graph_exhausted_retries_activates_fallback(monkeypatch):
    """Never relevant -> after MAX_RETRIES rewrites, fallback_mode=True."""
    monkeypatch.setattr(
        "src.graph.get_retriever",
        lambda: FakeRetriever([]),
    )
    with patch(
        "src.agents.doc_grader.structured_llm_grader",
        FakeChain(DocGrade(binary_score="no")),
    ), patch(
        "src.agents.query_rewriter.llm",
        FakeChain(AIMessage(content="rewritten query")),
    ), patch(
        "src.agents.web_search.web_search_tool.search",
        return_value=[],
    ), patch(
        "src.agents.web_search.web_search_tool.is_available",
        return_value=True,
    ), patch(
        "src.agents.generation.llm",
        FakeChain(AIMessage(content="web search answer")),
    ), patch(
        "src.agents.hallucination.structured_llm_grader",
        FakeChain(HallucinationGrade(binary_score="no")),
    ):
        final = await app.ainvoke(
            base_state(),
            config={"configurable": {"thread_id": "t3"}},
        )

    assert final["fallback_mode"] is True
    assert final["retry_count"] >= MAX_RETRIES


def test_graph_compile_has_expected_nodes():
    node_names = set(app.nodes.keys())
    expected = {
        "retrieve",
        "grade_documents",
        "query_rewriter",
        "generate",
        "hallucination_grader",
        "web_search",
        "fallback",
    }
    assert expected.issubset(node_names), node_names


# --------------------------------------------------------------------------- #
# New requirement tests
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_ingest_and_retrieve_exact_fact(monkeypatch):
    """Ingest a text document, then retrieve an exact fact via hybrid search."""
    from src.retrieval.hybrid_search import QdrantHybridSearch
    from langchain_core.documents import Document

    retriever = QdrantHybridSearch()
    retriever.clear_collection()

    doc = Document(
        page_content="The capital of France is Paris.",
        metadata={"source": "test.txt", "chunk": 0},
    )
    retriever.add_documents([doc])

    docs = await retriever.ahybrid_search("capital of France", k=4)
    assert len(docs) > 0
    assert any("Paris" in d.page_content for d in docs)


@pytest.mark.asyncio
async def test_out_of_scope_fallback_when_web_off(monkeypatch):
    """Out-of-scope question with web fallback OFF -> fallback_mode=True."""
    monkeypatch.setattr(
        "src.graph.get_retriever",
        lambda: FakeRetriever([]),
    )
    with patch(
        "src.agents.doc_grader.structured_llm_grader",
        FakeChain(DocGrade(binary_score="no")),
    ), patch(
        "src.agents.query_rewriter.llm",
        FakeChain(AIMessage(content="rewritten query")),
    ):
        final = await app.ainvoke(
            base_state({"web_search_enabled": False}),
            config={"configurable": {"thread_id": "t4"}},
        )

    assert final["fallback_mode"] is True
    assert final["retry_count"] >= MAX_RETRIES


@pytest.mark.asyncio
async def test_web_search_routing_when_web_on(monkeypatch):
    """No relevant local docs with web fallback ON -> routes to web_search."""
    monkeypatch.setattr(
        "src.graph.get_retriever",
        lambda: FakeRetriever([]),
    )
    with patch(
        "src.agents.doc_grader.structured_llm_grader",
        FakeChain(DocGrade(binary_score="yes")),
    ), patch(
        "src.agents.query_rewriter.llm",
        FakeChain(AIMessage(content="rewritten query")),
    ), patch(
        "src.agents.web_search.web_search_tool.search",
        return_value=[Document(page_content="web result", metadata={"source": "http://example.com"})],
    ), patch(
        "src.agents.web_search.web_search_tool.is_available",
        return_value=True,
    ), patch(
        "src.agents.generation.llm",
        FakeChain(AIMessage(content="web answer")),
    ), patch(
        "src.agents.hallucination.structured_llm_grader",
        FakeChain(HallucinationGrade(binary_score="yes")),
    ):
        final = await app.ainvoke(
            base_state({"web_search_enabled": True}),
            config={"configurable": {"thread_id": "t5"}},
        )

    assert final["fallback_mode"] is False
    assert final["generated_response"] == "web answer"
    assert final["is_hallucination_free"] is True


@pytest.mark.asyncio
async def test_fallback_grader_ainvoke_works(monkeypatch):
    """_FallbackGrader.ainvoke accepts the already-formatted prompt value and grades it."""
    import src.agents.doc_grader as doc_grader_module
    from langchain_core.runnables import Runnable

    class FakeLLM(Runnable):
        def with_structured_output(self, schema):
            raise RuntimeError("provider does not support with_structured_output")

        def invoke(self, input, config=None, **kwargs):
            return AIMessage(content="yes")

        async def ainvoke(self, input, config=None, **kwargs):
            return AIMessage(content="yes")

    monkeypatch.setattr(doc_grader_module, "_get_llm", lambda: FakeLLM())
    monkeypatch.setattr(doc_grader_module, "_structured_llm_grader", None)
    monkeypatch.setattr(doc_grader_module, "structured_llm_grader", None)

    grader = doc_grader_module._get_structured_grader()
    result = await grader.ainvoke(
        "Retrieved document:\n\nthe capital of France is Paris\n\nUser question: What is the capital of France?"
    )
    assert result.binary_score == "yes"