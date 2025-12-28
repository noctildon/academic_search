"""arXiv search tool for academic research."""

import json
from typing import Optional, List, Dict, Any
from agno.tools import Toolkit
from agno.utils.log import log_debug, log_error

try:
    import arxiv
except ImportError:
    arxiv = None


class ArxivSearchTool(Toolkit):
    """Toolkit for searching arXiv academic papers."""

    def __init__(
        self,
        max_results: Optional[int] = 10,
        sort_by: str = "relevance",
        sort_order: str = "descending",
        **kwargs,
    ):
        """Initialize arXiv search tool.

        Args:
            max_results: Maximum number of results to return (default 10)
            sort_by: Sort order - "relevance" or "submittedDate" (default "relevance")
            sort_order: "ascending" or "descending" (default "descending")
        """
        if arxiv is None:
            raise ImportError(
                "arxiv package is required. Install it with: pip install arxiv"
            )

        self.max_results = max_results or 10
        self.sort_by = sort_by
        self.sort_order = sort_order

        tools = [self.search_arxiv]
        super().__init__(name="arxiv_search", tools=tools, **kwargs)

    def search_arxiv(
        self,
        query: str,
        max_results: Optional[int] = None,
        sort_by: Optional[str] = None,
    ) -> str:
        """Search arXiv for academic papers.

        This tool searches arXiv (arxiv.org) for academic papers. Results are ranked
        by relevance by default, not by publication date, to help find older but
        relevant papers.

        Args:
            query: The search query (keywords, title, author, etc.)
            max_results: Maximum number of results to return (default uses tool default)
            sort_by: Sort order - "relevance" or "submittedDate" (default "relevance")

        Returns:
            str: JSON string containing search results with paper metadata
        """
        try:
            log_debug(f"Searching arXiv for: {query}")

            max_results = max_results or self.max_results
            sort_by = sort_by or self.sort_by

            # Map sort_by to arxiv sort criteria
            if sort_by == "submittedDate":
                sort_criterion = arxiv.SortCriterion.SubmittedDate
            else:
                # Default to relevance
                sort_criterion = arxiv.SortCriterion.Relevance

            # Map sort_order
            if self.sort_order == "ascending":
                sort_order = arxiv.SortOrder.Ascending
            else:
                sort_order = arxiv.SortOrder.Descending

            # Search arXiv
            search = arxiv.Search(
                query=query,
                max_results=max_results,
                sort_by=sort_criterion,
                sort_order=sort_order,
            )

            results = []
            for result in search.results():
                paper_data = {
                    "entry_id": result.entry_id,
                    "title": result.title,
                    "authors": [author.name for author in result.authors],
                    "summary": result.summary,
                    "published": result.published.isoformat() if result.published else None,
                    "updated": result.updated.isoformat() if result.updated else None,
                    "pdf_url": result.pdf_url,
                    "primary_category": result.primary_category,
                    "categories": result.categories,
                    "doi": result.doi,
                    "comment": result.comment,
                }
                results.append(paper_data)

            return json.dumps(
                {
                    "query": query,
                    "total_results": len(results),
                    "results": results,
                },
                indent=2,
            )

        except Exception as e:
            log_error(f"Error searching arXiv: {str(e)}")
            return json.dumps(
                {
                    "error": f"Failed to search arXiv: {str(e)}",
                    "query": query,
                    "results": [],
                }
            )

