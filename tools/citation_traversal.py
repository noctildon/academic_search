"""Citation traversal tool for finding related articles through citation graphs."""

import json
import asyncio
from typing import Optional, List, Dict, Any, Set
from agno.tools import Toolkit
from agno.utils.log import log_debug, log_error, log_warning
from .article_retrieval import ArticleRetrievalTool


class CitationTraversalTool(Toolkit):
    """Toolkit for traversing citation graphs to find related articles."""

    def __init__(
        self,
        article_retrieval: Optional[ArticleRetrievalTool] = None,
        citation_depth: int = 2,
        max_key_references: int = 5,
        min_citation_count: int = 10,
        **kwargs,
    ):
        """Initialize citation traversal tool.

        Args:
            article_retrieval: ArticleRetrievalTool instance (creates new one if not provided)
            citation_depth: Maximum traversal depth (default 2)
            max_key_references: Maximum key references to follow (default 5)
            min_citation_count: Minimum citation count to consider a key reference (default 10)
        """
        self.article_retrieval = article_retrieval or ArticleRetrievalTool()
        self.citation_depth = citation_depth
        self.max_key_references = max_key_references
        self.min_citation_count = min_citation_count
        self.visited_articles: Set[str] = set()  # Track visited to avoid cycles

        tools = [
            self.traverse_citations,
            self.expand_citation,
            self.find_cited_articles,
            self.reset_visited,
        ]
        super().__init__(name="citation_traversal", tools=tools, **kwargs)

    def _get_article_key(self, article: Dict[str, Any]) -> str:
        """Generate a unique key for an article."""
        if article.get("arxiv_id"):
            return f"arxiv:{article['arxiv_id']}"
        elif article.get("url"):
            return f"url:{article['url']}"
        else:
            return f"title:{article.get('title', '').lower().strip()}"

    def _is_key_reference(self, article: Dict[str, Any]) -> bool:
        """Determine if an article is a key reference (highly cited)."""
        citations = article.get("citations")
        if citations is None:
            return False
        return citations >= self.min_citation_count

    async def _extract_references_async(self, article: Dict[str, Any]) -> List[str]:
        """Extract reference information from an article.

        Note: This is a simplified implementation. In practice, you might need
        to parse PDFs or use APIs to get full reference lists.

        Args:
            article: Article dictionary to extract references from

        Returns:
            List of reference identifiers (titles, DOIs, etc.)
        """
        references = []

        # If article has references field, use it
        if article.get("references"):
            if isinstance(article["references"], list):
                references = article["references"]
            elif isinstance(article["references"], str):
                references = [r.strip() for r in article["references"].split(",")]

        # Try to extract from abstract or title mentions
        # This is a placeholder - real implementation would parse PDFs
        return references

    async def _find_cited_articles_async(
        self,
        references: List[str],
        max_results: int = None
    ) -> List[Dict[str, Any]]:
        """Find articles that match the given references.

        Args:
            references: List of reference identifiers
            max_results: Maximum number of articles to retrieve

        Returns:
            List of found article dictionaries
        """
        max_results = max_results or self.max_key_references
        found_articles = []

        for ref in references[:max_results * 2]:  # Search more to account for misses
            try:
                # If it looks like an arXiv ID, try direct lookup
                if ref.startswith("arXiv:") or ref.startswith("arxiv:") or ref.startswith("id:"):
                    arxiv_id = ref.split(":")[-1].split("v")[0]
                    result = self.article_retrieval.get_article_by_arxiv_id(arxiv_id)
                    result_data = json.loads(result)

                    if "error" not in result_data:
                        found_articles.append(result_data)
                else:
                    # Try searching by title/keywords
                    result = self.article_retrieval.search_all_sources(ref, max_per_source=1)
                    result_data = json.loads(result)

                    if result_data.get("results"):
                        found_articles.append(result_data["results"][0])
            except Exception as e:
                log_warning(f"Error finding cited article for {ref}: {e}")
                continue

            if len(found_articles) >= max_results:
                break

        return found_articles[:max_results]

    def traverse_citations(
        self,
        articles_json: str,
        depth: Optional[int] = None,
        auto_follow: bool = True,
    ) -> str:
        """Traverse citation graph from given articles.

        Args:
            articles_json: JSON string containing list of article dictionaries
            depth: Maximum traversal depth (None uses tool default)
            auto_follow: Whether to automatically follow key references

        Returns:
            JSON string containing articles including original and discovered ones
        """
        try:
            log_debug("Traversing citations from articles")

            # Parse input articles
            try:
                input_data = json.loads(articles_json)
                if isinstance(input_data, list):
                    articles = input_data
                elif isinstance(input_data, dict) and "results" in input_data:
                    articles = input_data["results"]
                elif isinstance(input_data, dict) and "articles" in input_data:
                    articles = input_data["articles"]
                else:
                    articles = [input_data]
            except json.JSONDecodeError:
                # If not JSON, treat as single article title
                articles = [{"title": articles_json}]

            depth = depth or self.citation_depth
            all_articles = list(articles)  # Start with original articles

            # Mark initial articles as visited
            for article in articles:
                article_key = self._get_article_key(article)
                self.visited_articles.add(article_key)

            if not auto_follow or depth <= 0:
                return json.dumps(
                    {
                        "total_articles": len(all_articles),
                        "articles": all_articles,
                    },
                    indent=2,
                )

            # Traverse up to specified depth
            async def traverse():
                current_level = articles
                for level in range(depth):
                    next_level = []

                    for article in current_level:
                        # Extract references
                        references = await self._extract_references_async(article)

                        if not references:
                            continue

                        # Find cited articles
                        cited_articles = await self._find_cited_articles_async(references)

                        # Filter to only key references if auto_follow is True
                        if auto_follow:
                            key_references = [
                                art for art in cited_articles
                                if self._is_key_reference(art)
                            ]
                            cited_articles = key_references[:self.max_key_references]

                        # Add new articles that haven't been visited
                        for cited_article in cited_articles:
                            article_key = self._get_article_key(cited_article)
                            if article_key not in self.visited_articles:
                                self.visited_articles.add(article_key)
                                all_articles.append(cited_article)
                                next_level.append(cited_article)

                    if not next_level:
                        break

                    current_level = next_level

                return all_articles

            # Run async traversal
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    try:
                        import nest_asyncio
                        nest_asyncio.apply()
                        all_articles = loop.run_until_complete(traverse())
                    except ImportError:
                        import concurrent.futures
                        with concurrent.futures.ThreadPoolExecutor() as executor:
                            future = executor.submit(asyncio.run, traverse())
                            all_articles = future.result()
                else:
                    all_articles = loop.run_until_complete(traverse())
            except RuntimeError:
                all_articles = asyncio.run(traverse())

            return json.dumps(
                {
                    "depth": depth,
                    "auto_follow": auto_follow,
                    "total_articles": len(all_articles),
                    "articles": all_articles,
                },
                indent=2,
            )

        except Exception as e:
            log_error(f"Error in traverse_citations: {str(e)}")
            return json.dumps(
                {
                    "error": f"Failed to traverse citations: {str(e)}",
                    "articles": [],
                }
            )

    def expand_citation(
        self,
        article_json: str,
        reference_identifier: str,
    ) -> str:
        """Expand a specific citation (user-triggered).

        Args:
            article_json: JSON string containing article dictionary
            reference_identifier: Identifier of the reference to expand

        Returns:
            JSON string containing found article or error
        """
        try:
            log_debug(f"Expanding citation: {reference_identifier}")

            # Parse input article
            try:
                article = json.loads(article_json)
            except json.JSONDecodeError:
                article = {"title": article_json}

            async def expand():
                references = await self._extract_references_async(article)

                if reference_identifier not in references:
                    return None

                found_articles = await self._find_cited_articles_async([reference_identifier], max_results=1)

                if found_articles:
                    found_article = found_articles[0]
                    article_key = self._get_article_key(found_article)
                    if article_key not in self.visited_articles:
                        self.visited_articles.add(article_key)
                    return found_article

                return None

            # Run async expansion
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    try:
                        import nest_asyncio
                        nest_asyncio.apply()
                        found_article = loop.run_until_complete(expand())
                    except ImportError:
                        import concurrent.futures
                        with concurrent.futures.ThreadPoolExecutor() as executor:
                            future = executor.submit(asyncio.run, expand())
                            found_article = future.result()
                else:
                    found_article = loop.run_until_complete(expand())
            except RuntimeError:
                found_article = asyncio.run(expand())

            if found_article:
                return json.dumps(found_article, indent=2)
            else:
                return json.dumps(
                    {
                        "error": f"Citation '{reference_identifier}' not found",
                        "reference_identifier": reference_identifier,
                    }
                )

        except Exception as e:
            log_error(f"Error in expand_citation: {str(e)}")
            return json.dumps(
                {
                    "error": f"Failed to expand citation: {str(e)}",
                    "reference_identifier": reference_identifier,
                }
            )

    def find_cited_articles(
        self,
        references_json: str,
        max_results: Optional[int] = None,
    ) -> str:
        """Find articles that match the given references.

        Args:
            references_json: JSON string containing list of reference identifiers
            max_results: Maximum number of articles to retrieve

        Returns:
            JSON string containing found articles
        """
        try:
            log_debug("Finding cited articles from references")

            # Parse references
            try:
                ref_data = json.loads(references_json)
                if isinstance(ref_data, list):
                    references = ref_data
                elif isinstance(ref_data, dict) and "references" in ref_data:
                    references = ref_data["references"]
                else:
                    references = [str(ref_data)]
            except json.JSONDecodeError:
                # If not JSON, treat as comma-separated string
                references = [r.strip() for r in references_json.split(",")]

            max_results = max_results or self.max_key_references

            # Run async search
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    try:
                        import nest_asyncio
                        nest_asyncio.apply()
                        found_articles = loop.run_until_complete(
                            self._find_cited_articles_async(references, max_results)
                        )
                    except ImportError:
                        import concurrent.futures
                        with concurrent.futures.ThreadPoolExecutor() as executor:
                            future = executor.submit(
                                asyncio.run,
                                self._find_cited_articles_async(references, max_results)
                            )
                            found_articles = future.result()
                else:
                    found_articles = loop.run_until_complete(
                        self._find_cited_articles_async(references, max_results)
                    )
            except RuntimeError:
                found_articles = asyncio.run(
                    self._find_cited_articles_async(references, max_results)
                )

            return json.dumps(
                {
                    "references_searched": len(references),
                    "articles_found": len(found_articles),
                    "articles": found_articles,
                },
                indent=2,
            )

        except Exception as e:
            log_error(f"Error in find_cited_articles: {str(e)}")
            return json.dumps(
                {
                    "error": f"Failed to find cited articles: {str(e)}",
                    "articles": [],
                }
            )

    def reset_visited(self) -> str:
        """Reset visited articles set (useful for new queries).

        Returns:
            JSON string confirming reset
        """
        self.visited_articles.clear()
        log_debug("Reset visited articles set")
        return json.dumps({"status": "reset", "message": "Visited articles set cleared"})

