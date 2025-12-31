"""Unified article retrieval tool for arXiv and Google Scholar."""

import json
import asyncio
import aiohttp
from typing import Optional, List, Dict, Any, Tuple
from datetime import datetime, timedelta
import xml.etree.ElementTree as ET

from agno.tools import Toolkit
from agno.utils.log import log_debug, log_error, log_warning
from scholarly import scholarly
from .async_utils import run_async
from .rate_limiter import rate_limiter
from .citation_formatter import format_citations_list


class ArticleRetrievalTool(Toolkit):
    """Toolkit for unified article retrieval from arXiv and Google Scholar."""

    def __init__(
        self,
        max_results_per_source: Optional[int] = 10,
        cache_ttl_hours: int = 24,
        download_dir: Optional[str] = "data/papers",
        **kwargs: Any,
    ) -> None:
        """Initialize article retrieval tool.

        Args:
            max_results_per_source: Maximum results per source (default 10)
            cache_ttl_hours: Cache time-to-live in hours (default 24)
            download_dir: Directory where papers are downloaded (default: data/papers)
            **kwargs: Additional arguments passed to parent class
        """
        self.max_results_per_source: int = max_results_per_source or 10
        self.arxiv_base_url: str = "http://export.arxiv.org/api/query"
        self.cache: Dict[str, Tuple[List[Dict[str, Any]], datetime]] = {}
        self.cache_ttl: timedelta = timedelta(hours=cache_ttl_hours)
        self.download_dir: str = download_dir or "data/papers"

        tools = [
            self.search_arxiv,
            self.search_google_scholar,
            self.search_openalex,
            self.search_all_sources,
            self.get_article_by_arxiv_id,
        ]
        super().__init__(name="article_retrieval", tools=tools, **kwargs)

    def _get_cached(self, cache_key: str) -> Optional[List[Dict[str, Any]]]:
        """Get cached results if not expired.

        Args:
            cache_key: Cache key to lookup

        Returns:
            Cached results if found and not expired, None otherwise
        """
        if cache_key in self.cache:
            results, timestamp = self.cache[cache_key]
            if datetime.now() - timestamp < self.cache_ttl:
                log_debug(f"Cache hit for: {cache_key}")
                return results
            else:
                # Cache expired, remove it
                del self.cache[cache_key]
        return None

    def _set_cache(self, cache_key: str, results: List[Dict[str, Any]]):
        """Cache results with timestamp.

        Args:
            cache_key: Cache key to store under
            results: Results to cache
        """
        self.cache[cache_key] = (results, datetime.now())
        log_debug(f"Cached results for: {cache_key}")

    def _check_paper_exists_locally(self, arxiv_id: Optional[str], pdf_url: Optional[str]) -> Optional[str]:
        """Check if a paper already exists in the download directory.

        Args:
            arxiv_id: arXiv ID of the paper
            pdf_url: PDF URL of the paper

        Returns:
            Path to local file if it exists, None otherwise
        """
        import os

        if not arxiv_id:
            return None

        # Check for common filename patterns
        possible_filenames = [
            f"{arxiv_id}.pdf",
            f"{arxiv_id}v1.pdf",
            f"{arxiv_id}v2.pdf",
            f"{arxiv_id}v3.pdf",
        ]

        for filename in possible_filenames:
            filepath = os.path.join(self.download_dir, filename)
            if os.path.exists(filepath):
                log_debug(f"✓ Found existing paper: {filepath}")
                return filepath

        return None

    def _mark_downloaded_papers(self, articles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Mark papers that are already downloaded locally.

        Args:
            articles: List of article dictionaries

        Returns:
            List of articles with 'downloaded' and 'local_path' fields added
        """
        for article in articles:
            arxiv_id = article.get("arxiv_id")
            pdf_url = article.get("pdf_url")

            local_path = self._check_paper_exists_locally(arxiv_id, pdf_url)

            if local_path:
                article["downloaded"] = True
                article["local_path"] = local_path
                log_debug(f"✓ Paper already downloaded: {article.get('title', 'Unknown')[:50]}")
            else:
                article["downloaded"] = False
                article["local_path"] = None

        return articles

    async def _search_arxiv_async(self, query: str, max_results: int) -> List[Dict[str, Any]]:
        """Search arXiv asynchronously with rate limiting and retry logic."""
        log_debug(f"🔍 [arXiv] Starting search - Query: '{query}', Max results: {max_results}")
        max_retries = 3
        retry_count = 0

        while retry_count < max_retries:
            try:
                # Apply rate limiting
                log_debug("⏱️  [arXiv] Checking rate limiter...")
                await rate_limiter.wait_if_needed("arxiv")
                log_debug("✓ [arXiv] Rate limiter check passed")

                params = {
                    "search_query": query,
                    "start": 0,
                    "max_results": max_results,
                    "sortBy": "relevance",
                    "sortOrder": "descending"
                }
                log_debug(f"📤 [arXiv] Request URL: {self.arxiv_base_url}")
                log_debug(f"📤 [arXiv] Request params: {params}")

                async with aiohttp.ClientSession() as session:
                    log_debug("🌐 [arXiv] Sending HTTP GET request...")
                    async with session.get(self.arxiv_base_url, params=params, timeout=aiohttp.ClientTimeout(total=30)) as response:
                        log_debug(f"📥 [arXiv] Received response - Status: {response.status}")

                        if response.status != 200:
                            log_warning(f"❌ [arXiv] API returned status {response.status}")
                            response_text = await response.text()
                            log_debug(f"❌ [arXiv] Response body: {response_text[:500]}")
                            return []

                        text = await response.text()
                        log_debug(f"✓ [arXiv] Response received - Length: {len(text)} characters")
                        log_debug(f"📄 [arXiv] First 300 chars: {text[:300]}")

                        parsed_results = self._parse_arxiv_response(text)
                        log_debug(f"✓ [arXiv] Parsed {len(parsed_results)} articles")

                        if parsed_results:
                            log_debug(f"📚 [arXiv] First result: {parsed_results[0].get('title', 'No title')[:100]}")
                        else:
                            log_warning(f"⚠️  [arXiv] No results found for query: '{query}'")

                        return parsed_results

            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                retry_count += 1
                if retry_count < max_retries:
                    wait_time = 2 ** retry_count  # Exponential backoff
                    log_warning(f"⚠️  [arXiv] Request failed (attempt {retry_count}/{max_retries}), retrying in {wait_time}s: {e}")
                    await asyncio.sleep(wait_time)
                else:
                    log_error(f"❌ [arXiv] Error searching arXiv after {max_retries} attempts: {e}")
                    return []
            except Exception as e:
                log_error(f"❌ [arXiv] Unexpected error: {type(e).__name__}: {e}")
                import traceback
                log_error(f"❌ [arXiv] Traceback: {traceback.format_exc()}")
                return []

        log_warning("⚠️  [arXiv] Exhausted all retry attempts")
        return []

    def _parse_arxiv_response(self, xml_text: str) -> List[Dict[str, Any]]:
        """Parse arXiv API XML response.

        Args:
            xml_text: Raw XML response from arXiv API

        Returns:
            List of parsed article dictionaries
        """
        log_debug("🔍 [arXiv Parser] Starting XML parsing...")
        articles: List[Dict[str, Any]] = []
        try:
            root = ET.fromstring(xml_text)
            namespace = {'atom': 'http://www.w3.org/2005/Atom'}

            entries = root.findall('atom:entry', namespace)
            log_debug(f"📊 [arXiv Parser] Found {len(entries)} entries in XML")

            for idx, entry in enumerate(entries):
                log_debug(f"📄 [arXiv Parser] Processing entry {idx + 1}/{len(entries)}")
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
                log_debug(f"✓ [arXiv Parser] Successfully parsed: {title_text[:80]}...")

        except Exception as e:
            log_error(f"❌ [arXiv Parser] Error parsing arXiv response: {type(e).__name__}: {e}")
            import traceback
            log_error(f"❌ [arXiv Parser] Traceback: {traceback.format_exc()}")

        log_debug(f"✓ [arXiv Parser] Completed - Parsed {len(articles)} articles total")

        # Mark papers that are already downloaded
        articles = self._mark_downloaded_papers(articles)

        return articles

    async def _search_google_scholar_async(self, query: str, max_results: int) -> List[Dict[str, Any]]:
        """Search Google Scholar asynchronously with rate limiting and retry logic.

        WARNING: Google Scholar search via 'scholarly' library is extremely slow and unreliable
        due to web scraping and Google's bot detection. Consider using SemanticScholar or arXiv
        for more reliable academic searches. This method may timeout or return no results.
        """
        log_warning("Google Scholar search is slow and may timeout. Consider using SemanticScholar or arXiv instead.")

        try:
            # Apply rate limiting
            await rate_limiter.wait_if_needed("google_scholar")

            articles = []

            # Run scholarly in executor to avoid blocking
            loop = asyncio.get_event_loop()

            def search_scholar():
                """Wrapper function to search Google Scholar.

                Note: scholarly library scrapes Google Scholar which is slow and may fail.
                """
                results = []
                search_query = scholarly.search_pubs(query)

                count = 0
                for pub in search_query:
                    if count >= max_results:
                        break

                    # Use basic publication data without fill() to improve speed
                    results.append(pub)
                    count += 1

                return results

            # Set aggressive timeout (20 seconds total) since scholarly is unreliable
            timeout_seconds = 20
            try:
                results = await asyncio.wait_for(
                    loop.run_in_executor(None, search_scholar),
                    timeout=timeout_seconds
                )
            except asyncio.TimeoutError:
                log_error(f"Google Scholar search timed out after {timeout_seconds}s. Use SemanticScholar or arXiv instead.")
                return []

            for result in results:
                # Extract year from publication info
                year = None
                bib = result.get('bib', {})

                if 'pub_year' in bib:
                    try:
                        year = int(bib['pub_year'])
                    except Exception as e:
                        log_error(f"Error extracting year from publication info: {e}")

                # Extract authors
                authors = []
                if 'author' in bib:
                    if isinstance(bib['author'], list):
                        authors = bib['author']
                    elif isinstance(bib['author'], str):
                        authors = [a.strip() for a in bib['author'].split(' and ')]

                article = {
                    "title": bib.get('title', 'Untitled'),
                    "authors": authors,
                    "abstract": bib.get('abstract', ''),
                    "year": year,
                    "source": "scholar",
                    "citations": result.get('num_citations'),
                    "url": result.get('pub_url') or result.get('eprint_url'),
                    "pdf_url": result.get('eprint_url'),
                    "retrieved_at": datetime.now().isoformat(),
                }

                articles.append(article)

            # Mark papers that are already downloaded
            articles = self._mark_downloaded_papers(articles)

            return articles

        except Exception as e:
            log_error(f"Error searching Google Scholar: {e}")
            log_warning("Google Scholar search failed. Recommend using SemanticScholar or arXiv tools instead.")
            return []

    async def _search_openalex_async(self, query: str, max_results: int) -> List[Dict[str, Any]]:
        """Search OpenAlex asynchronously with rate limiting.

        OpenAlex is a free, comprehensive scholarly database with 250M+ works.
        No API key required, but providing an email gets better rate limits.
        """
        log_debug(f"🔍 [OpenAlex] Starting search - Query: '{query}', Max results: {max_results}")

        base_url = "https://api.openalex.org/works"
        params = {
            "search": query,
            "per-page": max_results,
            "mailto": "academic.search@example.com"  # Polite pool for better rate limits
        }

        max_retries = 3
        retry_count = 0

        while retry_count < max_retries:
            try:
                # Apply rate limiting
                log_debug("⏱️  [OpenAlex] Checking rate limiter...")
                await rate_limiter.wait_if_needed("openalex")
                log_debug("✓ [OpenAlex] Rate limiter check passed")

                log_debug(f"📤 [OpenAlex] Request URL: {base_url}")
                log_debug(f"📤 [OpenAlex] Request params: {params}")

                async with aiohttp.ClientSession() as session:
                    log_debug("🌐 [OpenAlex] Sending HTTP GET request...")
                    async with session.get(base_url, params=params, timeout=aiohttp.ClientTimeout(total=30)) as response:
                        log_debug(f"📥 [OpenAlex] Received response - Status: {response.status}")

                        if response.status != 200:
                            log_warning(f"❌ [OpenAlex] API returned status {response.status}")
                            response_text = await response.text()
                            log_debug(f"❌ [OpenAlex] Response body: {response_text[:500]}")
                            return []

                        data = await response.json()
                        log_debug("✓ [OpenAlex] Response received - parsing results...")

                        parsed_results = self._parse_openalex_response(data)
                        log_debug(f"✓ [OpenAlex] Parsed {len(parsed_results)} articles")

                        if parsed_results:
                            log_debug(f"📚 [OpenAlex] First result: {parsed_results[0].get('title', 'No title')[:100]}")
                        else:
                            log_warning(f"⚠️  [OpenAlex] No results found for query: '{query}'")

                        return parsed_results

            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                retry_count += 1
                if retry_count < max_retries:
                    wait_time = 2 ** retry_count  # Exponential backoff
                    log_warning(f"⚠️  [OpenAlex] Request failed (attempt {retry_count}/{max_retries}), retrying in {wait_time}s: {e}")
                    await asyncio.sleep(wait_time)
                else:
                    log_error(f"❌ [OpenAlex] Error searching OpenAlex after {max_retries} attempts: {e}")
                    return []
            except Exception as e:
                log_error(f"❌ [OpenAlex] Unexpected error: {type(e).__name__}: {e}")
                import traceback
                log_error(f"❌ [OpenAlex] Traceback: {traceback.format_exc()}")
                return []

        log_warning("⚠️  [OpenAlex] Exhausted all retry attempts")
        return []

    def _parse_openalex_response(self, data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Parse OpenAlex API JSON response.

        Args:
            data: JSON response from OpenAlex API

        Returns:
            List of parsed article dictionaries
        """
        log_debug("🔍 [OpenAlex Parser] Starting JSON parsing...")
        articles: List[Dict[str, Any]] = []

        try:
            results = data.get("results", [])
            log_debug(f"📊 [OpenAlex Parser] Found {len(results)} works in response")

            for idx, work in enumerate(results):
                log_debug(f"📄 [OpenAlex Parser] Processing work {idx + 1}/{len(results)}")

                # Extract title
                title = work.get("title", "Untitled").strip()

                # Extract authors
                authors = []
                for authorship in work.get("authorships", []):
                    author = authorship.get("author", {})
                    name = author.get("display_name", "")
                    if name:
                        authors.append(name)

                # Extract abstract (inverted index format - reconstruct if available)
                abstract = ""
                abstract_inverted = work.get("abstract_inverted_index")
                if abstract_inverted:
                    # Reconstruct abstract from inverted index
                    words_dict = {}
                    for word, positions in abstract_inverted.items():
                        for pos in positions:
                            words_dict[pos] = word
                    if words_dict:
                        abstract = " ".join([words_dict[i] for i in sorted(words_dict.keys())])

                # Extract year
                year = work.get("publication_year")

                # Extract DOI
                doi = work.get("doi")
                if doi and doi.startswith("https://doi.org/"):
                    doi = doi.replace("https://doi.org/", "")

                # Extract URLs
                url = doi if doi else work.get("id")  # OpenAlex ID as fallback
                if doi:
                    url = f"https://doi.org/{doi}"

                # Extract PDF URL if available (open access)
                pdf_url = None
                open_access = work.get("open_access", {})
                if open_access.get("is_oa", False):
                    pdf_url = open_access.get("oa_url")

                # Extract journal/venue
                journal = None
                primary_location = work.get("primary_location", {})
                if primary_location:
                    source = primary_location.get("source", {})
                    journal = source.get("display_name")

                article = {
                    "title": title,
                    "authors": authors,
                    "abstract": abstract,
                    "year": year,
                    "source": "openalex",
                    "doi": doi,
                    "url": url,
                    "pdf_url": pdf_url,
                    "journal": journal,
                    "citations": work.get("cited_by_count", 0),
                    "is_open_access": open_access.get("is_oa", False),
                    "openalex_id": work.get("id"),
                    "retrieved_at": datetime.now().isoformat(),
                }

                articles.append(article)
                log_debug(f"✓ [OpenAlex Parser] Successfully parsed: {title[:80]}...")

        except Exception as e:
            log_error(f"❌ [OpenAlex Parser] Error parsing OpenAlex response: {type(e).__name__}: {e}")
            import traceback
            log_error(f"❌ [OpenAlex Parser] Traceback: {traceback.format_exc()}")

        log_debug(f"✓ [OpenAlex Parser] Completed - Parsed {len(articles)} articles total")

        # Mark papers that are already downloaded
        articles = self._mark_downloaded_papers(articles)

        return articles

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
            log_debug(f"🔍 [search_arxiv] Called with query: '{query}'")
            max_results = max_results or self.max_results_per_source
            log_debug(f"📊 [search_arxiv] Max results set to: {max_results}")

            # Check cache first
            cache_key = f"arxiv:{query}:{max_results}"
            log_debug(f"🔑 [search_arxiv] Cache key: {cache_key}")
            cached = self._get_cached(cache_key)
            if cached:
                log_debug(f"✓ [search_arxiv] Cache hit! Returning {len(cached)} cached results")
                return json.dumps(
                    {
                        "query": query,
                        "source": "arxiv",
                        "total_results": len(cached),
                        "results": cached,
                        "cached": True,
                    },
                    indent=2,
                )

            log_debug("⏳ [search_arxiv] Cache miss - Running async search...")
            # Run async function
            articles = run_async(self._search_arxiv_async(query, max_results))
            log_debug(f"✓ [search_arxiv] Async search completed - Got {len(articles)} articles")

            # Log how many are already downloaded
            downloaded_count = sum(1 for a in articles if a.get("downloaded", False))
            if downloaded_count > 0:
                log_debug(f"📥 [search_arxiv] {downloaded_count}/{len(articles)} papers already downloaded locally")

            # Cache results
            self._set_cache(cache_key, articles)
            log_debug("✓ [search_arxiv] Results cached")

            # Generate formatted citations for agent to use
            log_debug("📝 [search_arxiv] Generating formatted citations...")
            formatted_citations = format_citations_list(articles, style="apa") if articles else ""
            if formatted_citations:
                log_debug(f"✓ [search_arxiv] Generated citations - Length: {len(formatted_citations)} chars")
            else:
                log_warning("⚠️  [search_arxiv] No formatted citations generated")

            result = {
                "query": query,
                "source": "arxiv",
                "total_results": len(articles),
                "results": articles,
                "formatted_citations": formatted_citations,
            }

            log_debug(f"✓ [search_arxiv] Returning JSON response with {len(articles)} results")
            return json.dumps(result, indent=2)

        except Exception as e:
            log_error(f"❌ [search_arxiv] Error: {type(e).__name__}: {str(e)}")
            import traceback
            log_error(f"❌ [search_arxiv] Traceback: {traceback.format_exc()}")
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

            # Check cache first
            cache_key = f"scholar:{query}:{max_results}"
            cached = self._get_cached(cache_key)
            if cached:
                return json.dumps(
                    {
                        "query": query,
                        "source": "google_scholar",
                        "total_results": len(cached),
                        "results": cached,
                        "cached": True,
                    },
                    indent=2,
                )

            # Run async function
            articles = run_async(self._search_google_scholar_async(query, max_results))

            # Cache results
            self._set_cache(cache_key, articles)

            # Generate formatted citations for agent to use
            formatted_citations = format_citations_list(articles, style="apa") if articles else ""

            return json.dumps(
                {
                    "query": query,
                    "source": "google_scholar",
                    "total_results": len(articles),
                    "results": articles,
                    "formatted_citations": formatted_citations,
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

    def search_openalex(
        self,
        query: str,
        max_results: Optional[int] = None,
    ) -> str:
        """Search OpenAlex for articles.

        OpenAlex is a free, open, and comprehensive scholarly database with 250M+ works.
        No API key required. Excellent for academic research across all disciplines.

        Args:
            query: Search query
            max_results: Maximum number of results to return

        Returns:
            JSON string containing search results
        """
        try:
            log_debug(f"🔍 [search_openalex] Called with query: '{query}'")
            max_results = max_results or self.max_results_per_source
            log_debug(f"📊 [search_openalex] Max results set to: {max_results}")

            # Check cache first
            cache_key = f"openalex:{query}:{max_results}"
            log_debug(f"🔑 [search_openalex] Cache key: {cache_key}")
            cached = self._get_cached(cache_key)
            if cached:
                log_debug(f"✓ [search_openalex] Cache hit! Returning {len(cached)} cached results")
                return json.dumps(
                    {
                        "query": query,
                        "source": "openalex",
                        "total_results": len(cached),
                        "results": cached,
                        "cached": True,
                    },
                    indent=2,
                )

            log_debug("⏳ [search_openalex] Cache miss - Running async search...")
            # Run async function
            articles = run_async(self._search_openalex_async(query, max_results))
            log_debug(f"✓ [search_openalex] Async search completed - Got {len(articles)} articles")

            # Log how many are already downloaded
            downloaded_count = sum(1 for a in articles if a.get("downloaded", False))
            if downloaded_count > 0:
                log_debug(f"📥 [search_openalex] {downloaded_count}/{len(articles)} papers already downloaded locally")

            # Cache results
            self._set_cache(cache_key, articles)
            log_debug("✓ [search_openalex] Results cached")

            # Generate formatted citations for agent to use
            log_debug("📝 [search_openalex] Generating formatted citations...")
            formatted_citations = format_citations_list(articles, style="apa") if articles else ""
            if formatted_citations:
                log_debug(f"✓ [search_openalex] Generated citations - Length: {len(formatted_citations)} chars")
            else:
                log_warning("⚠️  [search_openalex] No formatted citations generated")

            result = {
                "query": query,
                "source": "openalex",
                "total_results": len(articles),
                "results": articles,
                "formatted_citations": formatted_citations,
            }

            log_debug(f"✓ [search_openalex] Returning JSON response with {len(articles)} results")
            return json.dumps(result, indent=2)

        except Exception as e:
            log_error(f"❌ [search_openalex] Error: {type(e).__name__}: {str(e)}")
            import traceback
            log_error(f"❌ [search_openalex] Traceback: {traceback.format_exc()}")
            return json.dumps(
                {
                    "error": f"Failed to search OpenAlex: {str(e)}",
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
            log_debug(f"🔍 [search_all_sources] Called with query: '{query}'")
            max_per_source = max_per_source or self.max_results_per_source
            log_debug(f"📊 [search_all_sources] Max per source: {max_per_source}")

            # Check cache first
            cache_key = f"all:{query}:{max_per_source}"
            log_debug(f"🔑 [search_all_sources] Cache key: {cache_key}")
            cached = self._get_cached(cache_key)
            if cached:
                log_debug(f"✓ [search_all_sources] Cache hit! Returning {len(cached)} cached results")
                return json.dumps(
                    {
                        "query": query,
                        "sources": ["arxiv", "google_scholar", "openalex"],
                        "total_results": len(cached),
                        "results": cached,
                        "cached": True,
                    },
                    indent=2,
                )

            log_debug("⏳ [search_all_sources] Cache miss - Searching all sources concurrently...")

            # Search all sources concurrently
            async def search_all():
                log_debug("🚀 [search_all_sources] Creating concurrent tasks...")
                arxiv_task = self._search_arxiv_async(query, max_per_source)
                scholar_task = self._search_google_scholar_async(query, max_per_source)
                openalex_task = self._search_openalex_async(query, max_per_source)

                log_debug("⏳ [search_all_sources] Waiting for all tasks to complete...")
                arxiv_results, scholar_results, openalex_results = await asyncio.gather(
                    arxiv_task,
                    scholar_task,
                    openalex_task,
                    return_exceptions=True
                )

                # Handle exceptions
                if isinstance(arxiv_results, Exception):
                    log_error(f"❌ [search_all_sources] arXiv task failed: {arxiv_results}")
                    arxiv_articles = []
                else:
                    arxiv_articles = arxiv_results
                    log_debug(f"✓ [search_all_sources] arXiv returned {len(arxiv_articles)} articles")

                if isinstance(scholar_results, Exception):
                    log_error(f"❌ [search_all_sources] Google Scholar task failed: {scholar_results}")
                    scholar_articles = []
                else:
                    scholar_articles = scholar_results
                    log_debug(f"✓ [search_all_sources] Google Scholar returned {len(scholar_articles)} articles")

                if isinstance(openalex_results, Exception):
                    log_error(f"❌ [search_all_sources] OpenAlex task failed: {openalex_results}")
                    openalex_articles = []
                else:
                    openalex_articles = openalex_results
                    log_debug(f"✓ [search_all_sources] OpenAlex returned {len(openalex_articles)} articles")

                # Combine and deduplicate by title
                log_debug("🔄 [search_all_sources] Combining and deduplicating results...")
                all_articles = arxiv_articles + scholar_articles + openalex_articles
                log_debug(f"📊 [search_all_sources] Combined total: {len(all_articles)} articles")

                seen_titles = set()
                unique_articles = []

                for article in all_articles:
                    title_lower = article.get("title", "").lower().strip()
                    if title_lower and title_lower not in seen_titles:
                        seen_titles.add(title_lower)
                        unique_articles.append(article)

                log_debug(f"✓ [search_all_sources] After deduplication: {len(unique_articles)} unique articles")
                return unique_articles

            # Run async function
            articles = run_async(search_all())
            log_debug(f"✓ [search_all_sources] Search completed with {len(articles)} total articles")

            # Log how many are already downloaded
            downloaded_count = sum(1 for a in articles if a.get("downloaded", False))
            if downloaded_count > 0:
                log_debug(f"📥 [search_all_sources] {downloaded_count}/{len(articles)} papers already downloaded locally")

            # Cache results
            self._set_cache(cache_key, articles)
            log_debug("✓ [search_all_sources] Results cached")

            # Generate formatted citations for agent to use
            log_debug("📝 [search_all_sources] Generating formatted citations...")
            formatted_citations = format_citations_list(articles, style="apa") if articles else ""
            if formatted_citations:
                log_debug(f"✓ [search_all_sources] Generated citations - Length: {len(formatted_citations)} chars")
            else:
                log_warning("⚠️  [search_all_sources] No formatted citations generated")

            result = {
                "query": query,
                "sources": ["arxiv", "google_scholar", "openalex"],
                "total_results": len(articles),
                "results": articles,
                "formatted_citations": formatted_citations,
            }

            log_debug("✓ [search_all_sources] Returning JSON response")
            return json.dumps(result, indent=2)

        except Exception as e:
            log_error(f"❌ [search_all_sources] Error: {type(e).__name__}: {str(e)}")
            import traceback
            log_error(f"❌ [search_all_sources] Traceback: {traceback.format_exc()}")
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

