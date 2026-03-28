import os
from importlib import import_module
from typing import Any, Literal

import httpx

try:
    from mcp.server.fastmcp import FastMCP
except ImportError:
    FastMCP = None


API_BASE_URL = os.getenv("RETRIEVAL_API_URL", "http://localhost:8000")
mcp = FastMCP("Doc-Background-Retrieval") if FastMCP else None


if mcp:
    @mcp.tool()
    async def retrieve_chunks(
        query: str,
        domain_name: str = "default",
        complexity_level: Literal["low", "high", "complex"] = "high",
        search_mode: Literal["hybrid", "vector", "keyword"] = "hybrid",
        top_k: int = 5,
        min_score: float = 0.0,
        use_graph: bool = True,
        use_rerank: bool = True,
        expand_query: bool = True,
    ) -> dict[str, Any]:
        """
        Search the document knowledge base to retrieve relevant context chunks.
        Use this when you only need raw information/context but want to write the answer yourself.

        Notes on arguments:
        - complexity_level must be one of: "low", "high", "complex"
        - search_mode must be one of: "hybrid", "vector", "keyword"
        """
        payload = {
            "query": query,
            "domain_name": domain_name,
            "complexity_level": complexity_level,
            "search_mode": search_mode,
            "top_k": top_k,
            "min_score": min_score,
            "use_graph": use_graph,
            "use_rerank": use_rerank,
            "expand_query": expand_query,
            "explain": False,
        }

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(f"{API_BASE_URL}/v1/retrieve", json=payload)
                response.raise_for_status()
                return response.json()
        except Exception as exc:
            return {"error": f"Retrieval API request failed: {exc}"}
        
        return {"error": "Unexpected execution fallthrough"}


    @mcp.tool()
    async def generate_rag_answer(
        query: str,
        domain_name: str = "default",
        complexity_level: Literal["low", "high", "complex"] = "high",
        search_mode: Literal["hybrid", "vector", "keyword"] = "hybrid",
        top_k: int = 5,
        max_tokens: int = 1024,
    ) -> dict[str, Any]:
        """
        Ask a question and have the document system generate a grounded answer with citations.
        Use this when you want a fully synthesized answer from the source documents.

        Notes on arguments:
        - complexity_level must be one of: "low", "high", "complex"
        - search_mode must be one of: "hybrid", "vector", "keyword"
        """
        payload = {
            "query": query,
            "domain_name": domain_name,
            "complexity_level": complexity_level,
            "search_mode": search_mode,
            "top_k": top_k,
            "max_tokens": max_tokens,
        }

        try:
            # RAG takes longer because of the LLM generation step
            async with httpx.AsyncClient(timeout=90.0) as client:
                response = await client.post(f"{API_BASE_URL}/v1/rag", json=payload)
                response.raise_for_status()
                return response.json()
        except Exception as exc:
            return {"error": f"RAG API request failed: {exc}"}
            
        return {"error": "Unexpected execution fallthrough"}


if __name__ == "__main__":
    import sys
    if mcp:
        try:
            mcp.run(transport="stdio")
        except KeyboardInterrupt:
            sys.exit(0)
        except Exception as e:
            import logging
            logging.error(f"MCP tool error: {e}", exc_info=True)
            sys.exit(1)
    else:
        print("MCP library not installed. Install with 'pip install mcp'")
        sys.exit(1)
