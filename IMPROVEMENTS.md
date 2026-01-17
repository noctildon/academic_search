# Academic Search System - Improvement Suggestions

This document outlines potential improvements and optimizations for the Academic Search Agent OS.

## Table of Contents

1. [Error Handling & Resilience](#1-error-handling--resilience)
2. [Performance Optimizations](#2-performance-optimizations)
3. [Configuration & Type Safety](#3-configuration--type-safety)
4. [Code Quality & DRY](#4-code-quality--dry)
5. [Logging & Observability](#5-logging--observability)
6. [Testing](#6-testing)
7. [Security](#7-security)
8. [Documentation](#8-documentation)
9. [Dependencies](#9-dependencies)
10. [Architectural Improvements](#10-architectural-improvements)
11. [Priority Matrix](#priority-matrix)
12. [Quick Wins](#quick-wins)

---

## 1. Error Handling & Resilience

### 1.1 Paper Ingestion Failures

**Location:** `workflows/synthesis_workflow.py` (line 153)

**Current Issue:**
Silent failures during paper ingestion with only logging, no retry logic.

**Suggested Fix:**
- Add retry logic with exponential backoff
- Aggregate and report errors at the end
- Consider partial success handling

```python
from tenacity import retry, stop_after_attempt, wait_exponential

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
async def ingest_paper_with_retry(paper: Dict[str, Any]) -> bool:
    """Ingest a paper with automatic retry on failure."""
    # ... ingestion logic
    pass

# Aggregate results
ingestion_results = await asyncio.gather(
    *[ingest_paper_with_retry(p) for p in top_papers],
    return_exceptions=True
)

successful = sum(1 for r in ingestion_results if r is True)
failed = sum(1 for r in ingestion_results if isinstance(r, Exception))
log_info(f"Ingestion complete: {successful} succeeded, {failed} failed")
```

### 1.2 Circuit Breaker Pattern

**Location:** All API tools in `tools/*.py`

**Current Issue:**
No protection against cascading failures when external APIs are down.

**Suggested Fix:**
Implement circuit breaker pattern for all external API calls.

```python
from circuitbreaker import circuit

class APICircuitBreaker:
    """Circuit breaker for external API calls."""

    def __init__(self, failure_threshold: int = 5, recovery_timeout: int = 30):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.failures: Dict[str, int] = defaultdict(int)
        self.last_failure: Dict[str, float] = {}
        self.state: Dict[str, str] = defaultdict(lambda: "closed")  # closed, open, half-open

    def is_available(self, api_name: str) -> bool:
        """Check if API is available based on circuit state."""
        if self.state[api_name] == "closed":
            return True
        elif self.state[api_name] == "open":
            if time.time() - self.last_failure[api_name] > self.recovery_timeout:
                self.state[api_name] = "half-open"
                return True
            return False
        else:  # half-open
            return True

    def record_success(self, api_name: str):
        """Record a successful API call."""
        self.failures[api_name] = 0
        self.state[api_name] = "closed"

    def record_failure(self, api_name: str):
        """Record a failed API call."""
        self.failures[api_name] += 1
        self.last_failure[api_name] = time.time()
        if self.failures[api_name] >= self.failure_threshold:
            self.state[api_name] = "open"
            log_warning(f"Circuit breaker OPEN for {api_name}")
```

---

## 2. Performance Optimizations

### 2.1 Connection Pooling

**Location:** `tools/article_retrieval.py`

**Current Issue:**
Each request creates a new `aiohttp.ClientSession`, which is inefficient.

```python
# Current (inefficient):
async with aiohttp.ClientSession() as session:
    async with session.get(...) as response:
        # ...
```

**Suggested Fix:**
Create and reuse a shared session at the class/module level.

```python
class ArticleRetrievalTool(Toolkit):
    """Toolkit for unified article retrieval."""

    _session: Optional[aiohttp.ClientSession] = None
    _connector: Optional[aiohttp.TCPConnector] = None

    def __init__(self, ...):
        # ... existing init
        pass

    @classmethod
    async def get_session(cls) -> aiohttp.ClientSession:
        """Get or create a shared aiohttp session with connection pooling."""
        if cls._session is None or cls._session.closed:
            cls._connector = aiohttp.TCPConnector(
                limit=100,  # Total connection pool size
                limit_per_host=10,  # Per-host connection limit
                ttl_dns_cache=300,  # DNS cache TTL
                enable_cleanup_closed=True,
            )
            cls._session = aiohttp.ClientSession(
                connector=cls._connector,
                timeout=aiohttp.ClientTimeout(total=30, connect=10),
            )
        return cls._session

    @classmethod
    async def close_session(cls):
        """Close the shared session (call on shutdown)."""
        if cls._session and not cls._session.closed:
            await cls._session.close()
        if cls._connector:
            await cls._connector.close()

    async def _search_arxiv_async(self, query: str, max_results: int) -> List[Dict[str, Any]]:
        session = await self.get_session()
        async with session.get(self.arxiv_base_url, params=params) as response:
            # ...
```

### 2.2 Async Embeddings

**Location:** `config/database.py`

**Current Issue:**
Embedder calls are synchronous and can block the event loop.

**Suggested Fix:**
Use async embedding methods or run in executor properly.

```python
class LoadBalancedEmbedder(OpenAIEmbedder):
    """Embedder that load-balances requests between multiple endpoints."""

    async def get_embedding_async(self, text: str) -> List[float]:
        """Async version of get_embedding."""
        loop = asyncio.get_event_loop()
        embedder, endpoint_name = self._get_next_embedder()

        if self.verbose:
            log_info(f"🔄 Load balancer using endpoint: {endpoint_name}")

        # Run blocking embedding call in thread pool
        return await loop.run_in_executor(
            None,
            embedder.get_embedding,
            text
        )

    async def get_embeddings_batch_async(self, texts: List[str]) -> List[List[float]]:
        """Get embeddings for multiple texts concurrently."""
        tasks = [self.get_embedding_async(text) for text in texts]
        return await asyncio.gather(*tasks)
```

### 2.3 Fuzzy Deduplication

**Location:** `utils/deduplication.py`

**Current Issue:**
Simple tuple-based comparison may miss near-duplicates with slight title variations.

**Suggested Fix:**
Use fuzzy string matching for title comparison.

```python
from rapidfuzz import fuzz
from typing import List, Dict, Any, Tuple

def deduplicate_papers(
    papers: List[Dict[str, Any]],
    title_similarity_threshold: float = 0.85
) -> List[Dict[str, Any]]:
    """Deduplicate papers using fuzzy matching for titles.

    Args:
        papers: List of paper dictionaries
        title_similarity_threshold: Minimum similarity ratio for title matching (0-1)

    Returns:
        List of unique papers
    """
    if not papers:
        return []

    unique_papers: List[Dict[str, Any]] = []
    seen_dois: set = set()
    seen_arxiv_ids: set = set()
    seen_titles: List[str] = []

    for paper in papers:
        doi = paper.get("doi", "").lower().strip()
        arxiv_id = paper.get("arxiv_id", "").lower().strip()
        title = paper.get("title", "").lower().strip()

        # Check exact DOI match
        if doi and doi in seen_dois:
            continue

        # Check exact arXiv ID match
        if arxiv_id and arxiv_id in seen_arxiv_ids:
            continue

        # Check fuzzy title match
        is_duplicate = False
        for seen_title in seen_titles:
            similarity = fuzz.ratio(title, seen_title) / 100.0
            if similarity >= title_similarity_threshold:
                is_duplicate = True
                break

        if is_duplicate:
            continue

        # Not a duplicate - add to results
        if doi:
            seen_dois.add(doi)
        if arxiv_id:
            seen_arxiv_ids.add(arxiv_id)
        if title:
            seen_titles.append(title)

        unique_papers.append(paper)

    return unique_papers


def merge_duplicate_papers(
    papers: List[Dict[str, Any]],
    title_similarity_threshold: float = 0.85
) -> List[Dict[str, Any]]:
    """Deduplicate and merge metadata from duplicate papers.

    When duplicates are found, merges metadata to create most complete record.
    """
    # Group potential duplicates
    groups: List[List[Dict[str, Any]]] = []

    for paper in papers:
        title = paper.get("title", "").lower().strip()
        matched = False

        for group in groups:
            representative_title = group[0].get("title", "").lower().strip()
            if fuzz.ratio(title, representative_title) / 100.0 >= title_similarity_threshold:
                group.append(paper)
                matched = True
                break

        if not matched:
            groups.append([paper])

    # Merge each group
    merged_papers = []
    for group in groups:
        merged = _merge_paper_metadata(group)
        merged_papers.append(merged)

    return merged_papers


def _merge_paper_metadata(papers: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge metadata from multiple paper records into one."""
    if len(papers) == 1:
        return papers[0]

    # Start with the paper that has the most metadata
    base = max(papers, key=lambda p: sum(1 for v in p.values() if v))
    merged = base.copy()

    # Fill in missing fields from other papers
    for paper in papers:
        for key, value in paper.items():
            if value and not merged.get(key):
                merged[key] = value
            # Prefer higher citation counts
            elif key == "citation_count" and value and value > merged.get(key, 0):
                merged[key] = value

    return merged
```

### 2.4 Caching Improvements

**Location:** `tools/article_retrieval.py`

**Current Issue:**
In-memory cache is lost on restart and doesn't scale.

**Suggested Fix:**
Add persistent caching with optional Redis backend.

```python
import hashlib
import pickle
from abc import ABC, abstractmethod
from pathlib import Path

class CacheBackend(ABC):
    """Abstract cache backend."""

    @abstractmethod
    def get(self, key: str) -> Optional[Any]:
        pass

    @abstractmethod
    def set(self, key: str, value: Any, ttl_seconds: int) -> None:
        pass

    @abstractmethod
    def delete(self, key: str) -> None:
        pass


class FileCacheBackend(CacheBackend):
    """File-based cache backend for persistence across restarts."""

    def __init__(self, cache_dir: str = "data/cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _get_path(self, key: str) -> Path:
        key_hash = hashlib.md5(key.encode()).hexdigest()
        return self.cache_dir / f"{key_hash}.cache"

    def get(self, key: str) -> Optional[Any]:
        path = self._get_path(key)
        if not path.exists():
            return None

        try:
            with open(path, 'rb') as f:
                data = pickle.load(f)

            if data['expires_at'] < time.time():
                path.unlink()
                return None

            return data['value']
        except Exception:
            return None

    def set(self, key: str, value: Any, ttl_seconds: int) -> None:
        path = self._get_path(key)
        data = {
            'value': value,
            'expires_at': time.time() + ttl_seconds,
        }
        with open(path, 'wb') as f:
            pickle.dump(data, f)

    def delete(self, key: str) -> None:
        path = self._get_path(key)
        if path.exists():
            path.unlink()


class RedisCacheBackend(CacheBackend):
    """Redis cache backend for distributed caching."""

    def __init__(self, redis_url: str = "redis://localhost:6379"):
        import redis
        self.client = redis.from_url(redis_url)

    def get(self, key: str) -> Optional[Any]:
        data = self.client.get(key)
        if data:
            return pickle.loads(data)
        return None

    def set(self, key: str, value: Any, ttl_seconds: int) -> None:
        self.client.setex(key, ttl_seconds, pickle.dumps(value))

    def delete(self, key: str) -> None:
        self.client.delete(key)
```

---

## 3. Configuration & Type Safety

### 3.1 Centralized Configuration with Pydantic

**Location:** `config/settings.py`

**Current Issue:**
Environment variables are accessed via `os.getenv()` scattered throughout the codebase.

**Suggested Fix:**
Use Pydantic `BaseSettings` for centralized, validated configuration.

```python
# config/settings.py
from typing import Optional, Literal
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # API Keys
    openrouter_api_key: str = Field(..., description="OpenRouter API key")
    github_token: str = Field(..., description="GitHub token for GitHub Models")
    semantic_scholar_api_key: Optional[str] = Field(None, description="Semantic Scholar API key")
    openai_api_key: Optional[str] = Field(None, description="OpenAI API key")

    # Model Configuration
    search_model_id: str = Field(
        default="openai/gpt-4o-mini",
        description="Model ID for search agent"
    )
    synthesis_model_id: str = Field(
        default="openai/gpt-4o",
        description="Model ID for synthesis agent"
    )

    # Search Configuration
    max_search_results: int = Field(default=10, ge=1, le=100)
    top_papers_to_ingest: int = Field(default=5, ge=1, le=20)
    cache_ttl_hours: int = Field(default=24, ge=1, le=168)

    # Rate Limiting
    semantic_scholar_rate_limit: float = Field(default=0.1, ge=0.0)
    arxiv_rate_limit: float = Field(default=0.0, ge=0.0)
    google_scholar_rate_limit: float = Field(default=1.0, ge=0.0)

    # Database Configuration
    memories_db_path: str = Field(default="data/memories.db")
    lancedb_path: str = Field(default="data/lancedb")
    papers_download_dir: str = Field(default="data/papers")

    # Embedder Configuration
    embedder_choice: Literal["openrouter", "github", "load-balanced"] = Field(
        default="load-balanced"
    )
    embedder_weights: list[int] = Field(default=[8, 1])

    # Server Configuration
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=7777)
    reload: bool = Field(default=True)

    @field_validator("embedder_weights")
    @classmethod
    def validate_embedder_weights(cls, v: list[int]) -> list[int]:
        if len(v) != 2:
            raise ValueError("embedder_weights must have exactly 2 elements")
        if any(w < 0 for w in v):
            raise ValueError("embedder_weights must be non-negative")
        return v


# Global settings instance (lazy loaded)
_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """Get the application settings (singleton)."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def validate_environment() -> None:
    """Validate all required environment variables are set."""
    from check_keys import validate_all_keys, print_validation_results
    from agno.utils.log import log_info

    settings = get_settings()  # This will raise if required vars are missing

    validation_results = validate_all_keys()
    print_validation_results(validation_results)

    if not validation_results["openrouter"]["ok"]:
        raise ValueError("OpenRouter API key is invalid or not set.")

    if not validation_results["github"]["ok"]:
        raise ValueError("GITHUB_TOKEN is not set.")

    log_info("✓ API key validation complete")
```

### 3.2 Type Hints Enhancement

Add comprehensive type hints throughout the codebase:

```python
# Example: tools/article_retrieval.py
from typing import TypedDict, NotRequired

class PaperMetadata(TypedDict):
    """Type definition for paper metadata."""
    title: str
    authors: list[str]
    abstract: NotRequired[str]
    year: NotRequired[int]
    source: str
    arxiv_id: NotRequired[str]
    doi: NotRequired[str]
    url: NotRequired[str]
    pdf_url: NotRequired[str]
    citation_count: NotRequired[int]
    reference_count: NotRequired[int]
    venue: NotRequired[str]
    publication_types: NotRequired[list[str]]
    downloaded: NotRequired[bool]
    local_path: NotRequired[str]


class SearchResults(TypedDict):
    """Type definition for search results."""
    query: str
    total_results: int
    results: list[PaperMetadata]
    formatted_citations: NotRequired[str]
    error: NotRequired[str]
```

---

## 4. Code Quality & DRY

### 4.1 Tool Factory Functions

**Location:** `agents/search_agent.py`, `agents/synthesis_agent.py`

**Current Issue:**
Tool instantiation is duplicated in both agent files.

**Suggested Fix:**
Create tool factory functions.

```python
# tools/factories.py
from typing import Optional
from .article_retrieval import ArticleRetrievalTool
from .semantic_scholar_search import SemanticScholarSearchTool
from .citation_graph import CitationGraphTool
from config.settings import get_settings


def create_article_retrieval_tool(
    max_results: Optional[int] = None,
    cache_ttl_hours: Optional[int] = None,
) -> ArticleRetrievalTool:
    """Factory function for ArticleRetrievalTool."""
    settings = get_settings()
    return ArticleRetrievalTool(
        max_results_per_source=max_results or settings.max_search_results,
        cache_ttl_hours=cache_ttl_hours or settings.cache_ttl_hours,
        download_dir=settings.papers_download_dir,
    )


def create_semantic_scholar_tool(
    max_results: Optional[int] = None,
) -> SemanticScholarSearchTool:
    """Factory function for SemanticScholarSearchTool."""
    settings = get_settings()
    return SemanticScholarSearchTool(
        api_key=settings.semantic_scholar_api_key,
        max_results=max_results or settings.max_search_results,
        rate_limit_delay=settings.semantic_scholar_rate_limit,
    )


def create_citation_graph_tool(
    max_depth: int = 2,
    max_papers_per_level: Optional[int] = None,
) -> CitationGraphTool:
    """Factory function for CitationGraphTool."""
    settings = get_settings()
    return CitationGraphTool(
        api_key=settings.semantic_scholar_api_key,
        max_depth=max_depth,
        max_papers_per_level=max_papers_per_level or settings.max_search_results,
        rate_limit_delay=settings.semantic_scholar_rate_limit,
    )
```

### 4.2 Shared HTTP Client Base Class

**Location:** `tools/semantic_scholar_search.py`, `tools/citation_graph.py`

**Current Issue:**
Duplicate HTTP request logic in multiple tools.

**Suggested Fix:**
Extract common HTTP logic into a base class.

```python
# tools/base_client.py
import time
import requests
from typing import Optional, Dict, Any
from abc import ABC
from agno.utils.log import log_debug, log_error, log_warning


class SemanticScholarBaseClient(ABC):
    """Base client for Semantic Scholar API interactions."""

    BASE_URL = "https://api.semanticscholar.org/graph/v1"

    def __init__(
        self,
        api_key: Optional[str] = None,
        rate_limit_delay: float = 0.1,
        timeout: int = 30,
        max_retries: int = 3,
    ):
        self.api_key = api_key
        self.rate_limit_delay = rate_limit_delay
        self.timeout = timeout
        self.max_retries = max_retries
        self._session: Optional[requests.Session] = None

    @property
    def session(self) -> requests.Session:
        """Get or create a requests session."""
        if self._session is None:
            self._session = requests.Session()
            self._session.headers.update(self._get_headers())
        return self._session

    def _get_headers(self) -> Dict[str, str]:
        """Get HTTP headers for API requests."""
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["x-api-key"] = self.api_key
        return headers

    def _make_request(
        self,
        endpoint: str,
        params: Optional[Dict] = None,
        method: str = "GET",
    ) -> Optional[Dict[str, Any]]:
        """Make an HTTP request with rate limiting and retries."""
        url = f"{self.BASE_URL}/{endpoint}"

        for attempt in range(self.max_retries):
            try:
                time.sleep(self.rate_limit_delay)

                response = self.session.request(
                    method=method,
                    url=url,
                    params=params,
                    timeout=self.timeout,
                )

                if response.status_code == 200:
                    return response.json()
                elif response.status_code == 429:
                    wait_time = 2 ** attempt
                    log_warning(f"Rate limited, waiting {wait_time}s before retry...")
                    time.sleep(wait_time)
                    continue
                elif response.status_code == 404:
                    log_debug(f"Resource not found: {url}")
                    return None
                else:
                    log_error(f"API request failed: {response.status_code} - {response.text[:200]}")
                    return None

            except requests.exceptions.Timeout:
                log_warning(f"Request timeout (attempt {attempt + 1}/{self.max_retries})")
                continue
            except requests.exceptions.RequestException as e:
                log_error(f"Request error: {str(e)}")
                return None

        log_error(f"Max retries exceeded for {url}")
        return None

    def close(self):
        """Close the session."""
        if self._session:
            self._session.close()
            self._session = None
```

---

## 5. Logging & Observability

### 5.1 Structured Logging

**Current Issue:**
Logging is done with print-style log calls without structure or context.

**Suggested Fix:**
Implement structured logging with context propagation.

```python
# utils/logging.py
import structlog
from typing import Any, Dict
from contextvars import ContextVar

# Context for request tracing
request_id_var: ContextVar[str] = ContextVar("request_id", default="")


def configure_logging(json_format: bool = False):
    """Configure structured logging."""
    processors = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
    ]

    if json_format:
        processors.append(structlog.processors.JSONRenderer())
    else:
        processors.append(structlog.dev.ConsoleRenderer(colors=True))

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(20),  # INFO level
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str) -> structlog.BoundLogger:
    """Get a logger with the given name."""
    return structlog.get_logger(name)


# Usage example:
# logger = get_logger(__name__)
# logger.info("search_started", query=query, source="arxiv", max_results=10)
# logger.info("search_completed", result_count=len(results), duration_ms=elapsed)
```

### 5.2 Request Tracing

Add correlation IDs for distributed tracing:

```python
# middleware/tracing.py
import uuid
from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware
from utils.logging import request_id_var


class TracingMiddleware(BaseHTTPMiddleware):
    """Middleware to add request tracing."""

    async def dispatch(self, request: Request, call_next):
        # Get or generate request ID
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        request_id_var.set(request_id)

        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id

        return response
```

### 5.3 Metrics Collection

Add timing metrics for API calls:

```python
# utils/metrics.py
import time
from contextlib import contextmanager
from typing import Dict, List
from collections import defaultdict
from dataclasses import dataclass, field
from threading import Lock


@dataclass
class MetricData:
    """Container for metric data."""
    count: int = 0
    total_time: float = 0.0
    min_time: float = float('inf')
    max_time: float = 0.0
    errors: int = 0


class MetricsCollector:
    """Simple metrics collector for API timing."""

    def __init__(self):
        self._metrics: Dict[str, MetricData] = defaultdict(MetricData)
        self._lock = Lock()

    @contextmanager
    def timer(self, metric_name: str):
        """Context manager to time operations."""
        start = time.perf_counter()
        error_occurred = False
        try:
            yield
        except Exception:
            error_occurred = True
            raise
        finally:
            elapsed = time.perf_counter() - start
            self._record(metric_name, elapsed, error_occurred)

    def _record(self, name: str, duration: float, error: bool):
        """Record a metric."""
        with self._lock:
            m = self._metrics[name]
            m.count += 1
            m.total_time += duration
            m.min_time = min(m.min_time, duration)
            m.max_time = max(m.max_time, duration)
            if error:
                m.errors += 1

    def get_stats(self) -> Dict[str, Dict[str, float]]:
        """Get all metric statistics."""
        with self._lock:
            return {
                name: {
                    "count": m.count,
                    "total_time": m.total_time,
                    "avg_time": m.total_time / m.count if m.count > 0 else 0,
                    "min_time": m.min_time if m.min_time != float('inf') else 0,
                    "max_time": m.max_time,
                    "error_rate": m.errors / m.count if m.count > 0 else 0,
                }
                for name, m in self._metrics.items()
            }


# Global metrics collector
metrics = MetricsCollector()

# Usage:
# with metrics.timer("arxiv_search"):
#     results = await search_arxiv(query)
```

---

## 6. Testing

### 6.1 Unit Tests

Create comprehensive unit tests for each module:

```python
# tests/test_article_retrieval.py
import pytest
from aioresponses import aioresponses
from tools.article_retrieval import ArticleRetrievalTool

MOCK_ARXIV_RESPONSE = """<?xml version="1.0"?>
<feed xmlns="http://www.w3.org/2005/Atom">
    <entry>
        <id>http://arxiv.org/abs/2301.00001v1</id>
        <title>Test Paper Title</title>
        <summary>This is a test abstract.</summary>
        <published>2023-01-01T00:00:00Z</published>
        <author><name>Test Author</name></author>
    </entry>
</feed>"""


@pytest.fixture
def article_tool():
    return ArticleRetrievalTool(max_results_per_source=5)


class TestArticleRetrievalTool:
    @pytest.mark.asyncio
    async def test_arxiv_search_returns_results(self, article_tool):
        with aioresponses() as m:
            m.get(
                "http://export.arxiv.org/api/query",
                body=MOCK_ARXIV_RESPONSE,
            )

            result = await article_tool._search_arxiv_async("machine learning", 5)

            assert len(result) == 1
            assert result[0]["title"] == "Test Paper Title"
            assert result[0]["source"] == "arxiv"

    @pytest.mark.asyncio
    async def test_arxiv_search_handles_timeout(self, article_tool):
        with aioresponses() as m:
            m.get(
                "http://export.arxiv.org/api/query",
                exception=asyncio.TimeoutError(),
            )

            result = await article_tool._search_arxiv_async("test", 5)
            assert result == []

    def test_parse_arxiv_response(self, article_tool):
        articles = article_tool._parse_arxiv_response(MOCK_ARXIV_RESPONSE)

        assert len(articles) == 1
        assert articles[0]["title"] == "Test Paper Title"
        assert articles[0]["authors"] == ["Test Author"]

    def test_cache_hit(self, article_tool):
        cache_key = "test_key"
        test_data = [{"title": "Cached Paper"}]

        article_tool._set_cache(cache_key, test_data)
        result = article_tool._get_cached(cache_key)

        assert result == test_data


# tests/test_deduplication.py
import pytest
from utils.deduplication import deduplicate_papers


class TestDeduplication:
    def test_removes_exact_duplicates(self):
        papers = [
            {"title": "Paper A", "doi": "10.1234/a", "arxiv_id": ""},
            {"title": "Paper A", "doi": "10.1234/a", "arxiv_id": ""},
        ]

        result = deduplicate_papers(papers)
        assert len(result) == 1

    def test_keeps_different_papers(self):
        papers = [
            {"title": "Paper A", "doi": "10.1234/a", "arxiv_id": ""},
            {"title": "Paper B", "doi": "10.1234/b", "arxiv_id": ""},
        ]

        result = deduplicate_papers(papers)
        assert len(result) == 2

    def test_deduplicates_by_doi(self):
        papers = [
            {"title": "Paper A v1", "doi": "10.1234/a", "arxiv_id": ""},
            {"title": "Paper A v2", "doi": "10.1234/a", "arxiv_id": ""},
        ]

        result = deduplicate_papers(papers)
        assert len(result) == 1

    def test_handles_empty_list(self):
        assert deduplicate_papers([]) == []
```

### 6.2 Integration Tests

```python
# tests/integration/test_workflow.py
import pytest
from unittest.mock import AsyncMock, patch
from workflows.synthesis_workflow import create_synthesis_step, create_academic_workflow


class TestAcademicWorkflow:
    @pytest.fixture
    def mock_synthesis_agent(self):
        agent = AsyncMock()
        agent.arun.return_value.content = "Test synthesis response"
        return agent

    @pytest.fixture
    def mock_knowledge_base(self):
        kb = AsyncMock()
        return kb

    @pytest.mark.asyncio
    async def test_synthesis_step_processes_valid_json(
        self, mock_synthesis_agent, mock_knowledge_base
    ):
        synthesis_step = create_synthesis_step(
            mock_synthesis_agent, mock_knowledge_base
        )

        step_input = StepInput(
            input="What is machine learning?",
            previous_step_content='{"results": [{"title": "ML Paper", "authors": ["Author"]}]}'
        )

        result = await synthesis_step(step_input)

        assert result.content == "Test synthesis response"
        mock_synthesis_agent.arun.assert_called_once()
```

### 6.3 Test Configuration

```python
# tests/conftest.py
import pytest
import asyncio
from typing import Generator

@pytest.fixture(scope="session")
def event_loop() -> Generator[asyncio.AbstractEventLoop, None, None]:
    """Create event loop for async tests."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
def mock_settings(monkeypatch):
    """Mock settings for tests."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "test-ss-key")
```

---

## 7. Security

### 7.1 Hardcoded Email

**Location:** `tools/article_retrieval.py` (line 368)

**Current Issue:**
```python
params = {
    "mailto": "academic.search@example.com"  # Hardcoded
}
```

**Suggested Fix:**
Move to configuration:

```python
# In Settings class
contact_email: str = Field(
    default="academic.search@example.com",
    description="Email for API polite pool access"
)

# In code
params = {
    "mailto": settings.contact_email
}
```

### 7.2 Input Sanitization

**Current Issue:**
User search queries are passed directly to external APIs without sanitization.

**Suggested Fix:**
Add input validation and sanitization:

```python
# utils/sanitization.py
import re
from typing import Optional


def sanitize_search_query(query: str, max_length: int = 500) -> str:
    """Sanitize user search query for safe API usage.

    Args:
        query: Raw user query
        max_length: Maximum allowed length

    Returns:
        Sanitized query string
    """
    if not query:
        return ""

    # Truncate to max length
    query = query[:max_length]

    # Remove control characters
    query = re.sub(r'[\x00-\x1f\x7f-\x9f]', '', query)

    # Normalize whitespace
    query = ' '.join(query.split())

    # Remove potentially harmful characters for API queries
    query = re.sub(r'[<>{}|\[\]\\^`]', '', query)

    return query.strip()


def validate_paper_id(paper_id: str, id_type: str = "semantic_scholar") -> bool:
    """Validate paper ID format.

    Args:
        paper_id: Paper ID to validate
        id_type: Type of ID (semantic_scholar, arxiv, doi)

    Returns:
        True if valid, False otherwise
    """
    patterns = {
        "semantic_scholar": r'^[a-f0-9]{40}$',
        "arxiv": r'^\d{4}\.\d{4,5}(v\d+)?$',
        "doi": r'^10\.\d{4,}/[^\s]+$',
    }

    pattern = patterns.get(id_type)
    if pattern:
        return bool(re.match(pattern, paper_id, re.IGNORECASE))
    return False
```

### 7.3 API Key Security

Ensure API keys are never logged:

```python
# utils/logging.py
def sanitize_log_data(data: Dict[str, Any]) -> Dict[str, Any]:
    """Remove sensitive data from log output."""
    sensitive_keys = {'api_key', 'token', 'password', 'secret', 'authorization'}

    def _sanitize(obj):
        if isinstance(obj, dict):
            return {
                k: '***REDACTED***' if k.lower() in sensitive_keys else _sanitize(v)
                for k, v in obj.items()
            }
        elif isinstance(obj, list):
            return [_sanitize(item) for item in obj]
        return obj

    return _sanitize(data)
```

---

## 8. Documentation

### 8.1 API Documentation

Add OpenAPI documentation for the FastAPI app:

```python
# main.py
from fastapi import FastAPI
from fastapi.openapi.utils import get_openapi

def custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema

    openapi_schema = get_openapi(
        title="Academic Search Agent OS",
        version="0.1.0",
        description="""
        # Academic Research Agent OS

        Search and synthesize information from scholarly articles using AI agents.

        ## Features
        - Multi-source academic search (arXiv, Semantic Scholar, Google Scholar, OpenAlex)
        - AI-powered synthesis of research findings
        - Citation graph traversal
        - Knowledge base with hybrid search

        ## Workflow
        1. Submit a research query
        2. Search agent retrieves relevant papers
        3. Papers are ingested into knowledge base
        4. Synthesis agent analyzes and summarizes findings
        """,
        routes=app.routes,
    )

    app.openapi_schema = openapi_schema
    return app.openapi_schema

app.openapi = custom_openapi
```

### 8.2 Configuration Documentation

Add `.env.example` file:

```bash
# .env.example - Copy to .env and fill in values

# Required API Keys
OPENROUTER_API_KEY=your_openrouter_key_here
GITHUB_TOKEN=your_github_token_here

# Optional API Keys
SEMANTIC_SCHOLAR_API_KEY=your_ss_key_here  # Optional, improves rate limits
OPENAI_API_KEY=your_openai_key_here  # Optional, for direct OpenAI access

# Model Configuration
SEARCH_MODEL_ID=openai/gpt-4o-mini
SYNTHESIS_MODEL_ID=openai/gpt-4o

# Server Configuration
HOST=0.0.0.0
PORT=7777

# Database Configuration
MEMORIES_DB_PATH=data/memories.db
LANCEDB_PATH=data/lancedb
PAPERS_DOWNLOAD_DIR=data/papers

# Embedder Configuration
EMBEDDER_CHOICE=load-balanced  # Options: openrouter, github, load-balanced
EMBEDDER_WEIGHTS=8,1  # openrouter:github ratio

# Feature Flags
ENABLE_GOOGLE_SCHOLAR=false  # Disabled by default due to unreliability
```

### 8.3 Architecture Diagram

Add to ARCHITECTURE.md:

```
┌─────────────────────────────────────────────────────────────────┐
│                         Agent OS Server                          │
│                      (FastAPI + WebSocket)                       │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                     Academic Research Workflow                   │
│  ┌──────────────┐         ┌──────────────┐                      │
│  │ Search Agent │ ──────▶ │Synthesis Step│ ──────▶ Response     │
│  └──────────────┘         └──────────────┘                      │
└─────────────────────────────────────────────────────────────────┘
         │                           │
         ▼                           ▼
┌────────────────────┐    ┌────────────────────┐
│   Search Tools     │    │  Synthesis Agent   │
│ ┌────────────────┐ │    │ ┌────────────────┐ │
│ │ ArticleRetrieval│ │    │ │ Follow-up Search│ │
│ │ SemanticScholar │ │    │ │ Citation Graph │ │
│ │ CitationGraph   │ │    │ │ Knowledge Search│ │
│ └────────────────┘ │    │ └────────────────┘ │
└────────────────────┘    └────────────────────┘
         │                           │
         ▼                           ▼
┌────────────────────────────────────────────────────────────────┐
│                      External APIs                              │
│  ┌──────┐ ┌──────────────┐ ┌─────────┐ ┌────────┐             │
│  │arXiv │ │SemanticScholar│ │OpenAlex │ │Scholar │             │
│  └──────┘ └──────────────┘ └─────────┘ └────────┘             │
└────────────────────────────────────────────────────────────────┘
         │
         ▼
┌────────────────────────────────────────────────────────────────┐
│                      Data Layer                                 │
│  ┌──────────────────┐    ┌────────────────────────────────────┐│
│  │   SQLite DB      │    │         LanceDB Knowledge Base     ││
│  │  (Memories)      │    │    (Hybrid Search + Embeddings)    ││
│  └──────────────────┘    └────────────────────────────────────┘│
│                                        │                        │
│                          ┌─────────────┴─────────────┐         │
│                          │   Paper PDFs (data/papers) │         │
│                          └───────────────────────────┘         │
└────────────────────────────────────────────────────────────────┘
```

---

## 9. Dependencies

### 9.1 Updated pyproject.toml

```toml
[project]
name = "academic-search"
version = "0.1.0"
description = "Academic Research Agent OS - Search and synthesize scholarly articles"
readme = "README.md"
requires-python = ">=3.12"
dependencies = [
    "agno>=2.3.21",
    "aiohttp>=3.9.0",
    "aiosqlite>=0.20.0",
    "anthropic>=0.26.0",
    "arxiv>=2.1.0",
    "azure-ai-inference>=1.0.0b9",
    "ddgs>=6.0.0",
    "fastapi[standard]>=0.111.0",
    "lancedb>=0.6.0",
    "mcp>=1.0.0",
    "nest-asyncio>=1.6.0",
    "openai>=1.30.0",
    "pandas>=2.2.0",
    "pydantic-settings>=2.2.0",
    "pypdf>=4.2.0",
    "python-dotenv>=1.0.0",
    "requests>=2.31.0",
    "rich>=13.7.0",
    "scholarly>=1.7.0",
    "sqlalchemy>=2.0.0",
    "tantivy>=0.22.0",
    "typer>=0.12.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.2.0",
    "pytest-asyncio>=0.23.0",
    "pytest-cov>=5.0.0",
    "aioresponses>=0.7.0",
    "mypy>=1.10.0",
    "ruff>=0.4.0",
    "pre-commit>=3.7.0",
]
fuzzy = [
    "rapidfuzz>=3.9.0",  # Optional fuzzy matching
]
redis = [
    "redis>=5.0.0",  # Optional Redis caching
]
metrics = [
    "prometheus-client>=0.20.0",  # Optional metrics export
]

[tool.ruff]
line-length = 100
target-version = "py312"

[tool.ruff.lint]
select = ["E", "F", "I", "N", "W", "UP", "B", "C4", "SIM"]
ignore = ["E501"]

[tool.mypy]
python_version = "3.12"
strict = true
warn_return_any = true
warn_unused_configs = true

[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]
addopts = "-v --cov=. --cov-report=term-missing"
```

---

## 10. Architectural Improvements

### 10.1 Background Task Queue

For async paper ingestion:

```python
# workers/paper_ingestion.py
from typing import Dict, Any
import asyncio
from arq import create_pool
from arq.connections import RedisSettings


async def ingest_paper_task(ctx: Dict[str, Any], paper: Dict[str, Any]) -> bool:
    """Background task to ingest a paper into knowledge base."""
    knowledge_base = ctx['knowledge_base']
    paper_ingester = ctx['paper_ingester']

    try:
        pdf_url = paper.get("pdf_url")
        url = paper.get("url")

        if pdf_url or url:
            result = paper_ingester.add_paper_from_url(
                url=pdf_url or url,
                metadata=paper,
                extract_full_text=bool(pdf_url),
            )
            return result
        return False
    except Exception as e:
        logger.error(f"Failed to ingest paper: {e}")
        return False


class WorkerSettings:
    functions = [ingest_paper_task]
    redis_settings = RedisSettings()

    @staticmethod
    async def on_startup(ctx: Dict[str, Any]):
        """Initialize worker context."""
        from config.database import get_knowledge_base
        from tools.paper_ingester import PaperIngester

        ctx['knowledge_base'] = get_knowledge_base()
        ctx['paper_ingester'] = PaperIngester(
            knowledge_base=ctx['knowledge_base']
        )
```

### 10.2 Knowledge Base Abstraction

```python
# knowledge/base.py
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional


class KnowledgeStore(ABC):
    """Abstract interface for knowledge storage backends."""

    @abstractmethod
    async def add_document(
        self,
        content: str,
        metadata: Dict[str, Any],
        embedding: Optional[List[float]] = None,
    ) -> str:
        """Add a document to the knowledge store."""
        pass

    @abstractmethod
    async def search(
        self,
        query: str,
        limit: int = 10,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Search the knowledge store."""
        pass

    @abstractmethod
    async def delete(self, doc_id: str) -> bool:
        """Delete a document from the knowledge store."""
        pass

    @abstractmethod
    async def get(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """Get a document by ID."""
        pass


class LanceDBKnowledgeStore(KnowledgeStore):
    """LanceDB implementation of knowledge store."""

    def __init__(self, uri: str, table_name: str, embedder):
        self.uri = uri
        self.table_name = table_name
        self.embedder = embedder
        self._db = None
        self._table = None

    # ... implementation


class ChromaDBKnowledgeStore(KnowledgeStore):
    """ChromaDB implementation of knowledge store (alternative)."""
    pass
```

---

## Priority Matrix

| Priority | Items | Effort | Impact |
|----------|-------|--------|--------|
| **🔴 High** | Connection pooling | Low | High |
| **🔴 High** | Pydantic settings | Medium | High |
| **🔴 High** | Comprehensive error handling | Medium | High |
| **🟡 Medium** | Unit tests | High | High |
| **🟡 Medium** | Circuit breakers | Medium | Medium |
| **🟡 Medium** | Structured logging | Medium | Medium |
| **🟡 Medium** | Fuzzy deduplication | Low | Medium |
| **🟢 Low** | Background task queue | High | Medium |
| **🟢 Low** | Redis caching | Medium | Low |
| **🟢 Low** | Architecture diagrams | Low | Low |
| **🟢 Low** | Metrics collection | Medium | Low |

---

## Quick Wins

These items can be implemented quickly with high value:

1. **Add connection pooling** (~30 min)
   - Create shared aiohttp session
   - Significant performance improvement

2. **Centralize config with Pydantic** (~1 hour)
   - Single source of truth for configuration
   - Validation and type safety

3. **Add fuzzy title deduplication** (~30 min)
   - Better duplicate detection
   - Cleaner search results

4. **Remove `pylance` from dependencies** (~1 min)
   - It's a VS Code extension, not a runtime dependency
   - Move to dev dependencies if needed

5. **Add `.env.example`** (~10 min)
   - Helps new developers set up quickly
   - Documents all configuration options

6. **Add pre-commit hooks** (~15 min)
   - Automated code quality checks
   - Consistent code formatting

---

## Implementation Order

Recommended implementation sequence:

1. **Phase 1 - Foundation** (1-2 days)
   - Pydantic settings
   - Connection pooling
   - Basic error handling improvements

2. **Phase 2 - Quality** (2-3 days)
   - Unit tests setup
   - Structured logging
   - Fuzzy deduplication

3. **Phase 3 - Resilience** (1-2 days)
   - Circuit breakers
   - Better retry logic
   - Input sanitization

4. **Phase 4 - Documentation** (1 day)
   - API documentation
   - Configuration docs
   - Architecture diagrams

5. **Phase 5 - Advanced** (3-5 days)
   - Background task queue
   - Redis caching
   - Metrics collection
