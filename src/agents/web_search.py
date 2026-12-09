import os
from typing import List, Optional

from langchain_core.documents import Document

try:
    from tavily import TavilyClient
except Exception:  # pragma: no cover - tavily optional
    TavilyClient = None  # type: ignore[assignment]

try:
    from ddgs import DDGS
except Exception:  # pragma: no cover - ddgs optional
    DDGS = None  # type: ignore[assignment]


class WebSearchTool:
    """Web search powered by Tavily, with DuckDuckGo as automatic fallback.

    Tries Tavily first (if TAVILY_API_KEY is set and available). Falls back to
    DuckDuckGo if Tavily is not configured, rate-limited, or errors out.
    """

    def __init__(self, max_results: int = 5):
        self.max_results = max_results
        self._tavily = None
        self._ddgs = None
        self._primary = "none"

        # Try Tavily first
        if TavilyClient:
            api_key = os.getenv("TAVILY_API_KEY")
            if api_key:
                try:
                    self._tavily = TavilyClient(api_key=api_key)
                    self._primary = "tavily"
                except Exception:
                    self._tavily = None

        # Try DuckDuckGo as secondary (always available if package installed)
        if DDGS:
            try:
                self._ddgs = DDGS()
                if self._primary == "none":
                    self._primary = "duckduckgo"
            except Exception:
                self._ddgs = None

    def is_available(self) -> bool:
        return self._tavily is not None or self._ddgs is not None

    def _search_tavily(self, query: str) -> List[Document]:
        if not self._tavily:
            return []
        try:
            response = self._tavily.search(
                query=query,
                max_results=self.max_results,
                include_answer=False,
            )
        except Exception:
            return []

        documents: List[Document] = []
        for result in response.get("results", []) or []:
            content = result.get("content") or result.get("snippet") or ""
            url = result.get("url", "")
            documents.append(
                Document(
                    page_content=content,
                    metadata={"source": url, "title": result.get("title", ""), "url": url},
                )
            )
        return documents

    def _search_duckduckgo(self, query: str) -> List[Document]:
        if not self._ddgs:
            return []
        documents: List[Document] = []
        try:
            for result in self._ddgs.text(query, max_results=self.max_results):
                content = result.get("body") or result.get("snippet") or ""
                url = result.get("href") or result.get("url") or ""
                title = result.get("title", "")
                documents.append(
                    Document(
                        page_content=content,
                        metadata={"source": url, "title": title, "url": url},
                    )
                )
        except Exception:
            return documents
        return documents

    def search(self, query: str) -> List[Document]:
        """Search with Tavily first, then DuckDuckGo fallback."""
        docs: List[Document] = []

        # Try Tavily first
        if self._tavily:
            docs = self._search_tavily(query)
            if docs:
                return docs
            # Tavily returned empty, try DDG fallback

        # Try DuckDuckGo
        if self._ddgs:
            docs = self._search_duckduckgo(query)
            if docs:
                return docs

        # Last resort: try Tavily again (might have been transient)
        if self._tavily:
            docs = self._search_tavily(query)

        return docs

    def primary_name(self) -> str:
        return self._primary


# Module-level singleton so the graph node can reuse the client.
web_search_tool = WebSearchTool()


async def web_search_node(state) -> dict:
    """Fallback node: searches the web via Tavily (DuckDuckGo fallback) when
    local retrieval is exhausted."""
    query = state.get("optimized_query") or state.get("original_query", "")
    logs = state.get("execution_logs", [])
    retries = state.get("retry_count", 0)

    if not web_search_tool.is_available():
        logs.append("Web Search: No web search backend available.")
        return {
            "retrieved_documents": [],
            "is_context_relevant": False,
            "execution_logs": logs,
        }

    docs = web_search_tool.search(query)
    backend = web_search_tool.primary_name()
    logs.append(f"Web Search: Fetched {len(docs)} result(s) from {backend} for '{query}'.")

    return {
        "retrieved_documents": docs,
        "is_context_relevant": len(docs) > 0,
        "execution_logs": logs,
        "retry_count": retries + 1,
        "web_search_used": True,
    }
