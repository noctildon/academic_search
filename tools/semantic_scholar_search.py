"""Semantic Scholar search tool for academic research."""

import json
import os
import time
import requests
from typing import Optional, List, Dict, Any
from agno.tools import Toolkit
from agno.utils.log import log_debug, log_error, log_warning


class SemanticScholarSearchTool(Toolkit):
    """Toolkit for searching Semantic Scholar academic papers."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        max_results: Optional[int] = 10,
        rate_limit_delay: float = 0.1,
        **kwargs: Any,
    ) -> None:
        """Initialize Semantic Scholar search tool.

        Args:
            api_key: Semantic Scholar API key (optional, uses free tier if not provided)
            max_results: Maximum number of results to return (default 10)
            rate_limit_delay: Delay between API calls in seconds (default 0.1)
            **kwargs: Additional arguments passed to parent class
        """
        self.api_key: Optional[str] = api_key or os.getenv("SEMANTIC_SCHOLAR_API_KEY")
        self.max_results: int = max_results or 10
        self.rate_limit_delay: float = rate_limit_delay
        self.base_url: str = "https://api.semanticscholar.org/graph/v1"

        tools = [self.search_semantic_scholar, self.get_paper_details]
        super().__init__(name="semantic_scholar_search", tools=tools, **kwargs)

    def _get_headers(self) -> Dict[str, str]:
        """Get HTTP headers for API requests."""
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["x-api-key"] = self.api_key
        return headers

    def _make_request(self, url: str, params: Optional[Dict] = None) -> Optional[Dict[str, Any]]:
        """Make an HTTP request with rate limiting."""
        try:
            time.sleep(self.rate_limit_delay)  # Rate limiting
            response = requests.get(url, headers=self._get_headers(), params=params, timeout=30)
            if response.status_code == 200:
                return response.json()
            elif response.status_code == 429:
                log_warning("Rate limit exceeded, waiting before retry...")
                time.sleep(1)
                return self._make_request(url, params)
            else:
                log_error(f"API request failed with status {response.status_code}")
                return None
        except Exception as e:
            log_error(f"Error making API request: {str(e)}")
            return None

    def search_semantic_scholar(
        self,
        query: str,
        max_results: Optional[int] = None,
        fields: Optional[str] = None,
    ) -> str:
        """Search Semantic Scholar for academic papers.

        This tool searches Semantic Scholar for academic papers. Results are ranked
        by relevance, not by publication date, to help find older but relevant papers.

        Args:
            query: The search query (keywords, title, author, etc.)
            max_results: Maximum number of results to return (default uses tool default)
            fields: Comma-separated list of fields to return (default: title,authors,year,abstract,url,doi,citationCount)

        Returns:
            str: JSON string containing search results with paper metadata
        """
        try:
            log_debug(f"Searching Semantic Scholar for: {query}")

            max_results = max_results or self.max_results
            fields = (
                fields
                or "title,authors,year,abstract,url,doi,citationCount,venue,publicationTypes,referenceCount"
            )

            url = f"{self.base_url}/paper/search"
            params = {
                "query": query,
                "limit": max_results,
                "fields": fields,
                "sort": "relevance",  # Sort by relevance, not date
            }

            data = self._make_request(url, params)
            if data is None:
                return json.dumps(
                    {
                        "error": "Failed to search Semantic Scholar",
                        "query": query,
                        "results": [],
                    }
                )

            results = []
            for paper in data.get("data", []):
                paper_data = {
                    "paper_id": paper.get("paperId"),
                    "title": paper.get("title"),
                    "authors": [
                        f"{a.get('name', '')}" for a in paper.get("authors", [])
                    ],
                    "year": paper.get("year"),
                    "abstract": paper.get("abstract"),
                    "url": paper.get("url"),
                    "doi": paper.get("doi"),
                    "citation_count": paper.get("citationCount", 0),
                    "reference_count": paper.get("referenceCount", 0),
                    "venue": paper.get("venue"),
                    "publication_types": paper.get("publicationTypes", []),
                }
                results.append(paper_data)

            return json.dumps(
                {
                    "query": query,
                    "total_results": data.get("total", len(results)),
                    "results": results,
                },
                indent=2,
            )

        except Exception as e:
            log_error(f"Error searching Semantic Scholar: {str(e)}")
            return json.dumps(
                {
                    "error": f"Failed to search Semantic Scholar: {str(e)}",
                    "query": query,
                    "results": [],
                }
            )

    def get_paper_details(
        self,
        paper_id: str,
        fields: Optional[str] = None,
    ) -> str:
        """Get detailed information about a specific paper by ID.

        Args:
            paper_id: Semantic Scholar paper ID
            fields: Comma-separated list of fields to return

        Returns:
            str: JSON string containing detailed paper information
        """
        try:
            log_debug(f"Fetching paper details for: {paper_id}")

            fields = (
                fields
                or "title,authors,year,abstract,url,doi,citationCount,venue,publicationTypes,referenceCount,citations,references"
            )

            url = f"{self.base_url}/paper/{paper_id}"
            params = {"fields": fields}

            data = self._make_request(url, params)
            if data is None:
                return json.dumps(
                    {
                        "error": f"Failed to fetch paper details for {paper_id}",
                        "paper_id": paper_id,
                    }
                )

            # Format the response
            paper_data = {
                "paper_id": data.get("paperId"),
                "title": data.get("title"),
                "authors": [
                    {
                        "name": a.get("name"),
                        "author_id": a.get("authorId"),
                    }
                    for a in data.get("authors", [])
                ],
                "year": data.get("year"),
                "abstract": data.get("abstract"),
                "url": data.get("url"),
                "doi": data.get("doi"),
                "citation_count": data.get("citationCount", 0),
                "reference_count": data.get("referenceCount", 0),
                "venue": data.get("venue"),
                "publication_types": data.get("publicationTypes", []),
                "citations": [
                    {
                        "paper_id": c.get("paperId"),
                        "title": c.get("title"),
                        "year": c.get("year"),
                    }
                    for c in data.get("citations", [])[:10]  # Limit to first 10
                ],
                "references": [
                    {
                        "paper_id": r.get("paperId"),
                        "title": r.get("title"),
                        "year": r.get("year"),
                    }
                    for r in data.get("references", [])[:10]  # Limit to first 10
                ],
            }

            return json.dumps(paper_data, indent=2)

        except Exception as e:
            log_error(f"Error fetching paper details: {str(e)}")
            return json.dumps(
                {
                    "error": f"Failed to fetch paper details: {str(e)}",
                    "paper_id": paper_id,
                }
            )

