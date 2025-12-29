"""Unified article retrieval tool for arXiv and Google Scholar."""

import json
import asyncio
import aiohttp
from typing import Optional, List, Dict, Any
from datetime import datetime
import xml.etree.ElementTree as ET

from agno.tools import Toolkit
from agno.utils.log import log_debug, log_error
from ddgs import DDGS


class ArticleRetrievalTool(Toolkit):
    """Toolkit for unified article retrieval from arXiv and Google Scholar."""

    def __init__(
        self,
        max_results_per_source: Optional[int] = 10,
        **kwargs,
    ):
        """Initialize article retrieval tool.

        Args:
            max_results_per_source: Maximum results per source (default 10)
        """
        self.max_results_per_source = max_results_per_source or 10
        self.arxiv_base_url = "http://export.arxiv.org/api/query"
        self.cache: Dict[str, Dict[str, Any]] = {}  # Simple cache by title

        tools = [
            self.search_arxiv,
            self.search_google_scholar,
            self.search_all_sources,
            self.get_article_by_arxiv_id,
        ]
        super().__init__(name="article_retrieval", tools=tools, **kwargs)

    async def _search_arxiv_async(self, query: str, max_results: int) -> List[Dict[str, Any]]:
        """Search arXiv asynchronously."""
        try:
            params = {
                "search_query": query,
                "start": 0,
                "max_results": max_results,
                "sortBy": "relevance",
                "sortOrder": "descending"
            }

            async with aiohttp.ClientSession() as session:
                async with session.get(self.arxiv_base_url, params=params) as response:
                    if response.status != 200:
                        return []

                    text = await response.text()
                    return self._parse_arxiv_response(text)

        except Exception as e:
            log_error(f"Error searching arXiv: {e}")
            return []

    def _parse_arxiv_response(self, xml_text: str) -> List[Dict[str, Any]]:
        """Parse arXiv API XML response."""
        articles = []
        try:
            root = ET.fromstring(xml_text)
            namespace = {'atom': 'http://www.w3.org/2005/Atom'}

            for entry in root.findall('atom:entry', namespace):
                title = entry.find('atom:title', namespace)
                title_text = title.text.strip().replace('\n', ' ') if title is not None else "Untitled"

                # Extract authors
                authors = []
                for author in entry.findall('atom:author', namespace):
                    name = author.find('atom:name', namespace)
                    if name is not None:
                        authors.append(name.text)

                # Extract abstract
                summary = entry.find('atom:summary', namespace)
                abstract = summary.text.strip() if summary is not None else ""

                # Extract publication date
                published = entry.find('atom:published', namespace)
                year = None
                if published is not None:
                    try:
                        year = int(published.text[:4])
                    except Exception as e:
                        log_error(f"Error extracting year from publication info: {e}")

                # Extract arXiv ID and links
                arxiv_id = None
                pdf_url = None
                url = None

                id_elem = entry.find('atom:id', namespace)
                if id_elem is not None:
                    arxiv_id = id_elem.text.split('/')[-1]
                    url = f"https://arxiv.org/abs/{arxiv_id}"
                    pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"

                article = {
                    "title": title_text,
                    "authors": authors,
                    "abstract": abstract,
                    "year": year,
                    "source": "arxiv",
                    "arxiv_id": arxiv_id,
                    "url": url,
                    "pdf_url": pdf_url,
                    "retrieved_at": datetime.now().isoformat(),
                }

                articles.append(article)

        except Exception as e:
            log_error(f"Error parsing arXiv response: {e}")

        return articles

    async def _search_google_scholar_async(self, query: str, max_results: int) -> List[Dict[str, Any]]:
        """Search Google Scholar asynchronously."""
        try:
            articles = []

            # Run DDGS in executor to avoid blocking
            loop = asyncio.get_event_loop()
            with DDGS() as ddgs:
                results = await loop.run_in_executor(
                    None,
                    lambda: list(ddgs.scholar(keywords=query, max_results=max_results))
                )

                for result in results:
                    # Extract year from publication info
                    year = None
                    if 'year' in result:
                        try:
                            year = int(result['year'])
                        except Exception as e:
                            log_error(f"Error extracting year from publication info: {e}")

                    # Extract authors
                    authors = []
                    if 'authors' in result:
                        if isinstance(result['authors'], list):
                            authors = result['authors']
                        elif isinstance(result['authors'], str):
                            authors = [a.strip() for a in result['authors'].split(',')]

                    article = {
                        "title": result.get('title', 'Untitled'),
                        "authors": authors,
                        "abstract": result.get('abstract', ''),
                        "year": year,
                        "source": "scholar",
                        "citations": result.get('cited_by', {}).get('value') if 'cited_by' in result else None,
                        "url": result.get('url'),
                        "pdf_url": result.get('pdf', {}).get('url') if 'pdf' in result else None,
                        "retrieved_at": datetime.now().isoformat(),
                    }

                    articles.append(article)

            return articles

        except Exception as e:
            log_error(f"Error searching Google Scholar: {e}")
            return []

    def search_arxiv(
        self,
        query: str,
        max_results: Optional[int] = None,
    ) -> str:
        """Search arXiv for articles.

        Args:
            query: Search query
            max_results: Maximum number of results to return

        Returns:
            JSON string containing search results
        """
        try:
            log_debug(f"Searching arXiv for: {query}")
            max_results = max_results or self.max_results_per_source

            # Run async function
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    # If loop is running, use nest_asyncio if available
                    try:
                        import nest_asyncio
                        nest_asyncio.apply()
                        articles = loop.run_until_complete(self._search_arxiv_async(query, max_results))
                    except ImportError:
                        # Fallback: create new event loop in thread
                        import concurrent.futures
                        with concurrent.futures.ThreadPoolExecutor() as executor:
                            future = executor.submit(asyncio.run, self._search_arxiv_async(query, max_results))
                            articles = future.result()
                else:
                    articles = loop.run_until_complete(self._search_arxiv_async(query, max_results))
            except RuntimeError:
                # No event loop, create one
                articles = asyncio.run(self._search_arxiv_async(query, max_results))

            return json.dumps(
                {
                    "query": query,
                    "source": "arxiv",
                    "total_results": len(articles),
                    "results": articles,
                },
                indent=2,
            )

        except Exception as e:
            log_error(f"Error in search_arxiv: {str(e)}")
            return json.dumps(
                {
                    "error": f"Failed to search arXiv: {str(e)}",
                    "query": query,
                    "results": [],
                }
            )

    def search_google_scholar(
        self,
        query: str,
        max_results: Optional[int] = None,
    ) -> str:
        """Search Google Scholar for articles.

        Args:
            query: Search query
            max_results: Maximum number of results to return

        Returns:
            JSON string containing search results
        """
        try:
            log_debug(f"Searching Google Scholar for: {query}")
            max_results = max_results or self.max_results_per_source

            # Run async function
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    try:
                        import nest_asyncio
                        nest_asyncio.apply()
                        articles = loop.run_until_complete(self._search_google_scholar_async(query, max_results))
                    except ImportError:
                        import concurrent.futures
                        with concurrent.futures.ThreadPoolExecutor() as executor:
                            future = executor.submit(asyncio.run, self._search_google_scholar_async(query, max_results))
                            articles = future.result()
                else:
                    articles = loop.run_until_complete(self._search_google_scholar_async(query, max_results))
            except RuntimeError:
                articles = asyncio.run(self._search_google_scholar_async(query, max_results))

            return json.dumps(
                {
                    "query": query,
                    "source": "google_scholar",
                    "total_results": len(articles),
                    "results": articles,
                },
                indent=2,
            )

        except Exception as e:
            log_error(f"Error in search_google_scholar: {str(e)}")
            return json.dumps(
                {
                    "error": f"Failed to search Google Scholar: {str(e)}",
                    "query": query,
                    "results": [],
                }
            )

    def search_all_sources(
        self,
        query: str,
        max_per_source: Optional[int] = None,
    ) -> str:
        """Search all available sources concurrently.

        Args:
            query: Search query
            max_per_source: Maximum results per source

        Returns:
            JSON string containing combined results from all sources
        """
        try:
            log_debug(f"Searching all sources for: {query}")
            max_per_source = max_per_source or self.max_results_per_source

            # Search both sources concurrently
            async def search_all():
                arxiv_task = self._search_arxiv_async(query, max_per_source)
                scholar_task = self._search_google_scholar_async(query, max_per_source)

                arxiv_results, scholar_results = await asyncio.gather(
                    arxiv_task,
                    scholar_task,
                    return_exceptions=True
                )

                # Handle exceptions
                arxiv_articles = arxiv_results if not isinstance(arxiv_results, Exception) else []
                scholar_articles = scholar_results if not isinstance(scholar_results, Exception) else []

                # Combine and deduplicate by title
                all_articles = arxiv_articles + scholar_articles
                seen_titles = set()
                unique_articles = []

                for article in all_articles:
                    title_lower = article.get("title", "").lower().strip()
                    if title_lower and title_lower not in seen_titles:
                        seen_titles.add(title_lower)
                        unique_articles.append(article)

                return unique_articles

            # Run async function
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    try:
                        import nest_asyncio
                        nest_asyncio.apply()
                        articles = loop.run_until_complete(search_all())
                    except ImportError:
                        import concurrent.futures
                        with concurrent.futures.ThreadPoolExecutor() as executor:
                            future = executor.submit(asyncio.run, search_all())
                            articles = future.result()
                else:
                    articles = loop.run_until_complete(search_all())
            except RuntimeError:
                articles = asyncio.run(search_all())

            return json.dumps(
                {
                    "query": query,
                    "sources": ["arxiv", "google_scholar"],
                    "total_results": len(articles),
                    "results": articles,
                },
                indent=2,
            )

        except Exception as e:
            log_error(f"Error in search_all_sources: {str(e)}")
            return json.dumps(
                {
                    "error": f"Failed to search all sources: {str(e)}",
                    "query": query,
                    "results": [],
                }
            )

    def get_article_by_arxiv_id(
        self,
        arxiv_id: str,
    ) -> str:
        """Retrieve a specific article by arXiv ID.

        Args:
            arxiv_id: arXiv identifier (e.g., "2301.12345")

        Returns:
            JSON string containing article information or error
        """
        try:
            log_debug(f"Fetching article by arXiv ID: {arxiv_id}")

            # Remove version suffix if present
            arxiv_id_clean = arxiv_id.split('v')[0]

            # Search for the article
            result = self.search_arxiv(f"id:{arxiv_id_clean}", max_results=1)
            result_data = json.loads(result)

            if result_data.get("results"):
                article = result_data["results"][0]
                return json.dumps(article, indent=2)
            else:
                return json.dumps(
                    {
                        "error": f"Article with arXiv ID {arxiv_id} not found",
                        "arxiv_id": arxiv_id,
                    }
                )

        except Exception as e:
            log_error(f"Error in get_article_by_arxiv_id: {str(e)}")
            return json.dumps(
                {
                    "error": f"Failed to get article: {str(e)}",
                    "arxiv_id": arxiv_id,
                }
            )

