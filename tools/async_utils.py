"""Async utilities for tools."""
import asyncio
from typing import TypeVar, Coroutine

T = TypeVar('T')


def run_async(coro: Coroutine[None, None, T]) -> T:
    """Run async coroutine in sync context, handling various event loop scenarios.

    Args:
        coro: Async coroutine to run

    Returns:
        Result from the coroutine
    """
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            # Event loop already running, use nest_asyncio or thread
            try:
                import nest_asyncio
                nest_asyncio.apply()
                return loop.run_until_complete(coro)
            except ImportError:
                # Fallback: run in thread pool
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor() as executor:
                    future = executor.submit(asyncio.run, coro)
                    return future.result()
        else:
            return loop.run_until_complete(coro)
    except RuntimeError:
        # No event loop
        return asyncio.run(coro)
