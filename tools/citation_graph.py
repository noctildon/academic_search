"""Citation graph traversal tool for academic research."""

import json
import os
import time
import requests
from typing import Optional, List, Dict, Any, Set
from agno.tools import Toolkit
from agno.utils.log import log_debug, log_error
from .citation_formatter import format_citations_list


class CitationGraphTool(Toolkit):
    """Toolkit for traversing citation graphs to find related papers."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        max_depth: int = 2,
        max_papers_per_level: int = 10,
        rate_limit_delay: float = 0.1,
        **kwargs: Any,
    ) -> None:
        """Initialize citation graph tool.

        Args:
            api_key: Semantic Scholar API key (optional)
            max_depth: Maximum depth to traverse (default 2)
            max_papers_per_level: Maximum papers to fetch per level (default 10)
            rate_limit_delay: Delay between API calls in seconds (default 0.1)
            **kwargs: Additional arguments passed to parent class
        """
        self.api_key: Optional[str] = api_key or os.getenv("SEMANTIC_SCHOLAR_API_KEY")
        self.max_depth: int = max_depth
        self.max_papers_per_level: int = max_papers_per_level
        self.rate_limit_delay: float = rate_limit_delay
        self.base_url: str = "https://api.semanticscholar.org/graph/v1"

        tools = [self.traverse_citations, self.traverse_references, self.find_related_papers]
        super().__init__(name="citation_graph", tools=tools, **kwargs)

    def _get_headers(self) -> Dict[str, str]:
        """Get HTTP headers for API requests."""
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["x-api-key"] = self.api_key
        return headers

    def _make_request(self, url: str, params: Optional[Dict] = None) -> Optional[Dict[str, Any]]:
        """Make an HTTP request with rate limiting."""
        try:
            time.sleep(self.rate_limit_delay)
            response = requests.get(url, headers=self._get_headers(), params=params, timeout=30)
            if response.status_code == 200:
                return response.json()
            elif response.status_code == 429:
                log_debug("Rate limit exceeded, waiting before retry...")
                time.sleep(1)
                return self._make_request(url, params)
            else:
                log_error(f"API request failed with status {response.status_code}")
                return None
        except Exception as e:
            log_error(f"Error making API request: {str(e)}")
            return None

    def _fetch_paper_citations(self, paper_id: str, limit: int) -> List[Dict[str, Any]]:
        """Fetch papers that cite the given paper."""
        url = f"{self.base_url}/paper/{paper_id}/citations"
        params = {
            "limit": limit,
            "fields": "title,authors,year,abstract,url,doi,citationCount",
        }
        data = self._make_request(url, params)
        if data and "data" in data:
            return [
                {
                    "paper_id": item.get("citingPaper", {}).get("paperId"),
                    "title": item.get("citingPaper", {}).get("title"),
                    "authors": [
                        a.get("name", "") for a in item.get("citingPaper", {}).get("authors", [])
                    ],
                    "year": item.get("citingPaper", {}).get("year"),
                    "abstract": item.get("citingPaper", {}).get("abstract"),
                    "url": item.get("citingPaper", {}).get("url"),
                    "doi": item.get("citingPaper", {}).get("doi"),
                    "citation_count": item.get("citingPaper", {}).get("citationCount", 0),
                }
                for item in data["data"]
            ]
        return []

    def _fetch_paper_references(self, paper_id: str, limit: int) -> List[Dict[str, Any]]:
        """Fetch papers that the given paper references."""
        url = f"{self.base_url}/paper/{paper_id}/references"
        params = {
            "limit": limit,
            "fields": "title,authors,year,abstract,url,doi,citationCount",
        }
        data = self._make_request(url, params)
        if data and "data" in data:
            return [
                {
                    "paper_id": item.get("citedPaper", {}).get("paperId"),
                    "title": item.get("citedPaper", {}).get("title"),
                    "authors": [
                        a.get("name", "") for a in item.get("citedPaper", {}).get("authors", [])
                    ],
                    "year": item.get("citedPaper", {}).get("year"),
                    "abstract": item.get("citedPaper", {}).get("abstract"),
                    "url": item.get("citedPaper", {}).get("url"),
                    "doi": item.get("citedPaper", {}).get("doi"),
                    "citation_count": item.get("citedPaper", {}).get("citationCount", 0),
                }
                for item in data["data"]
            ]
        return []

    def traverse_citations(
        self,
        paper_id: str,
        max_depth: Optional[int] = None,
        max_papers: Optional[int] = None,
    ) -> str:
        """Traverse the citation graph forward (papers that cite this paper).

        This tool finds papers that cite the given paper, and optionally traverses
        deeper to find papers that cite those papers. Useful for finding newer related work.

        Args:
            paper_id: Semantic Scholar paper ID
            max_depth: Maximum depth to traverse (default uses tool default)
            max_papers: Maximum papers to fetch per level (default uses tool default)

        Returns:
            str: JSON string containing citation graph traversal results
        """
        try:
            log_debug(f"Traversing citations for paper: {paper_id}")

            max_depth = max_depth or self.max_depth
            max_papers = max_papers or self.max_papers_per_level

            visited: Set[str] = {paper_id}
            results: List[Dict[str, Any]] = []
            current_level = [paper_id]
            level = 0

            while level < max_depth and current_level:
                next_level = []
                level_papers = []

                for pid in current_level[:max_papers]:
                    citations = self._fetch_paper_citations(pid, max_papers)
                    for citation in citations:
                        cid = citation.get("paper_id")
                        if cid and cid not in visited:
                            visited.add(cid)
                            next_level.append(cid)
                            citation["depth"] = level + 1
                            level_papers.append(citation)

                results.extend(level_papers)
                current_level = next_level
                level += 1

            # Generate formatted citations for agent to use
            formatted_citations = format_citations_list(results, style="apa") if results else ""

            return json.dumps(
                {
                    "paper_id": paper_id,
                    "traversal_type": "citations",
                    "max_depth": max_depth,
                    "total_papers_found": len(results),
                    "papers": results,
                    "formatted_citations": formatted_citations,
                },
                indent=2,
            )

        except Exception as e:
            log_error(f"Error traversing citations: {str(e)}")
            return json.dumps(
                {
                    "error": f"Failed to traverse citations: {str(e)}",
                    "paper_id": paper_id,
                }
            )

    def traverse_references(
        self,
        paper_id: str,
        max_depth: Optional[int] = None,
        max_papers: Optional[int] = None,
    ) -> str:
        """Traverse the citation graph backward (papers that this paper references).

        This tool finds papers that the given paper references, and optionally traverses
        deeper to find older related work. Useful for finding foundational papers.

        Args:
            paper_id: Semantic Scholar paper ID
            max_depth: Maximum depth to traverse (default uses tool default)
            max_papers: Maximum papers to fetch per level (default uses tool default)

        Returns:
            str: JSON string containing reference graph traversal results
        """
        try:
            log_debug(f"Traversing references for paper: {paper_id}")

            max_depth = max_depth or self.max_depth
            max_papers = max_papers or self.max_papers_per_level

            visited: Set[str] = {paper_id}
            results: List[Dict[str, Any]] = []
            current_level = [paper_id]
            level = 0

            while level < max_depth and current_level:
                next_level = []
                level_papers = []

                for pid in current_level[:max_papers]:
                    references = self._fetch_paper_references(pid, max_papers)
                    for reference in references:
                        rid = reference.get("paper_id")
                        if rid and rid not in visited:
                            visited.add(rid)
                            next_level.append(rid)
                            reference["depth"] = level + 1
                            level_papers.append(reference)

                results.extend(level_papers)
                current_level = next_level
                level += 1

            # Generate formatted citations for agent to use
            formatted_citations = format_citations_list(results, style="apa") if results else ""

            return json.dumps(
                {
                    "paper_id": paper_id,
                    "traversal_type": "references",
                    "max_depth": max_depth,
                    "total_papers_found": len(results),
                    "papers": results,
                    "formatted_citations": formatted_citations,
                },
                indent=2,
            )

        except Exception as e:
            log_error(f"Error traversing references: {str(e)}")
            return json.dumps(
                {
                    "error": f"Failed to traverse references: {str(e)}",
                    "paper_id": paper_id,
                }
            )

    def find_related_papers(
        self,
        paper_id: str,
        max_results: Optional[int] = None,
    ) -> str:
        """Find papers related to the given paper (citations and references combined).

        This tool finds both papers that cite the given paper and papers that the given
        paper references, providing a comprehensive view of related work.

        Args:
            paper_id: Semantic Scholar paper ID
            max_results: Maximum number of results to return per direction

        Returns:
            str: JSON string containing related papers
        """
        try:
            log_debug(f"Finding related papers for: {paper_id}")

            max_results = max_results or self.max_papers_per_level

            # Fetch both citations and references
            citations = self._fetch_paper_citations(paper_id, max_results)
            references = self._fetch_paper_references(paper_id, max_results)

            # Mark direction
            for citation in citations:
                citation["relation"] = "cites_this_paper"
            for reference in references:
                reference["relation"] = "cited_by_this_paper"

            # Generate formatted citations for agent to use
            all_papers = citations + references
            formatted_citations = format_citations_list(all_papers, style="apa") if all_papers else ""

            return json.dumps(
                {
                    "paper_id": paper_id,
                    "citations": citations,
                    "references": references,
                    "total_related": len(citations) + len(references),
                    "formatted_citations": formatted_citations,
                },
                indent=2,
            )

        except Exception as e:
            log_error(f"Error finding related papers: {str(e)}")
            return json.dumps(
                {
                    "error": f"Failed to find related papers: {str(e)}",
                    "paper_id": paper_id,
                }
            )

