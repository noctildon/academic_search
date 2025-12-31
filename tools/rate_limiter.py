"""Shared rate limiter for API calls."""

import asyncio
import time
from collections import defaultdict
from typing import Dict


class RateLimiter:
    """Shared rate limiter for API calls across all tools."""

    def __init__(self) -> None:
        """Initialize rate limiter with API-specific intervals."""
        self.last_call: Dict[str, float] = defaultdict(float)
        self.min_intervals: Dict[str, float] = {
            "semantic_scholar": 0.1,  # 10 calls/sec
            "arxiv": 0.0,  # No limit
            "google_scholar": 1.0,  # Conservative: 1 call/sec
        }

    async def wait_if_needed(self, api_name: str) -> None:
        """Wait if needed to respect rate limit for the specified API.

        Args:
            api_name: Name of the API (e.g., "semantic_scholar", "arxiv")
        """
        min_interval = self.min_intervals.get(api_name, 0.1)
        last_call = self.last_call[api_name]
        elapsed = time.time() - last_call

        if elapsed < min_interval:
            wait_time = min_interval - elapsed
            await asyncio.sleep(wait_time)

        self.last_call[api_name] = time.time()

    def update_interval(self, api_name: str, interval: float) -> None:
        """Update the minimum interval for a specific API.

        Args:
            api_name: Name of the API
            interval: Minimum interval in seconds between calls
        """
        self.min_intervals[api_name] = interval


# Global rate limiter instance
rate_limiter: RateLimiter = RateLimiter()
