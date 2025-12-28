"""Google Scholar search tool for academic research."""

import json
import time
from typing import Optional, List, Dict, Any
from agno.tools import Toolkit
from agno.utils.log import log_debug, log_error, log_warning

from scholarly import scholarly
from ddgs import DDGS


class GoogleScholarSearchTool(Toolkit):
    """Toolkit for searching Google Scholar academic papers."""

    def __init__(
        self,
        max_results: Optional[int] = 10,
        rate_limit_delay: float = 1.0,
        **kwargs,
    ):
        """Initialize Google Scholar search tool.

        Args:
            max_results: Maximum number of results to return (default 10)
            rate_limit_delay: Delay between API calls in seconds (default 1.0)
        """
        self.max_results = max_results or 10
        self.rate_limit_delay = rate_limit_delay

        tools = [self.search_google_scholar]
        super().__init__(name="google_scholar_search", tools=tools, **kwargs)

    def _search_with_scholarly(self, query: str, max_results: int) -> List[Dict[str, Any]]:
        """Search using scholarly library."""
        try:
            log_debug("Using scholarly library for Google Scholar search")
            search_query = scholarly.search_pubs(query)
            results = []

            for i, pub in enumerate(search_query):
                if i >= max_results:
                    break

                # Get full details
                try:
                    filled = scholarly.fill(pub)
                    paper_data = {
                        "title": filled.get("bib", {}).get("title", ""),
                        "authors": filled.get("bib", {}).get("author", []),
                        "year": filled.get("bib", {}).get("pub_year"),
                        "venue": filled.get("bib", {}).get("venue", ""),
                        "abstract": filled.get("bib", {}).get("abstract", ""),
                        "url": filled.get("pub_url", ""),
                        "citation_count": filled.get("num_citations", 0),
                        "eprint_url": filled.get("eprint_url", ""),
                    }
                    results.append(paper_data)
                    time.sleep(self.rate_limit_delay)  # Rate limiting
                except Exception as e:
                    log_warning(f"Error filling publication details: {str(e)}")
                    continue

            return results

        except Exception as e:
            log_error(f"Error with scholarly search: {str(e)}")
            return []

    def _search_with_ddgs(self, query: str, max_results: int) -> List[Dict[str, Any]]:
        """Search using DuckDuckGo as fallback."""
        try:
            log_debug("Using DuckDuckGo for Google Scholar search")
            ddgs = DDGS()
            results = []

            # Search with site:scholar.google.com filter
            search_query = f"{query} site:scholar.google.com"
            search_results = ddgs.text(
                search_query,
                max_results=max_results,
                region="wt-wt",
                safesearch="off",
            )

            for result in search_results:
                paper_data = {
                    "title": result.get("title", ""),
                    "snippet": result.get("body", ""),
                    "url": result.get("href", ""),
                    "authors": [],  # DDGS doesn't provide structured author data
                    "year": None,
                    "abstract": result.get("body", ""),
                    "citation_count": None,
                    "venue": None,
                }
                results.append(paper_data)

            return results

        except Exception as e:
            log_error(f"Error with DuckDuckGo search: {str(e)}")
            return []

    def search_google_scholar(
        self,
        query: str,
        max_results: Optional[int] = None,
    ) -> str:
        """Search Google Scholar for academic papers.

        This tool searches Google Scholar for academic papers. It uses the scholarly
        library if available, otherwise falls back to DuckDuckGo search.

        Args:
            query: The search query (keywords, title, author, etc.)
            max_results: Maximum number of results to return (default uses tool default)

        Returns:
            str: JSON string containing search results with paper metadata
        """
        try:
            log_debug(f"Searching Google Scholar for: {query}")

            max_results = max_results or self.max_results

            # Try scholarly first
            results = self._search_with_scholarly(query, max_results)
            if results:
                return json.dumps(
                    {
                        "query": query,
                        "total_results": len(results),
                        "results": results,
                        "source": "scholarly",
                    },
                    indent=2,
                )
            else:
                log_warning("Scholarly search returned no results, falling back to DuckDuckGo")

            # Fallback to DuckDuckGo
            results = self._search_with_ddgs(query, max_results)
            return json.dumps(
                {
                    "query": query,
                    "total_results": len(results),
                    "results": results,
                    "source": "duckduckgo",
                },
                indent=2,
            )

        except Exception as e:
            log_error(f"Error searching Google Scholar: {str(e)}")
            return json.dumps(
                {
                    "error": f"Failed to search Google Scholar: {str(e)}",
                    "query": query,
                    "results": [],
                }
            )

