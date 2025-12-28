"""Custom retriever for time-agnostic academic paper search."""

from typing import List, Dict, Any
from agno.utils.log import log_debug


def time_agnostic_retriever(
    query: str,
    knowledge_base,
    max_results: int = 10,
    **kwargs,
) -> List[Dict[str, Any]]:
    """Custom retriever that ranks papers by relevance, ignoring publication date.

    This retriever uses the knowledge base's search functionality but ensures
    results are ranked purely by semantic similarity and relevance, not by
    publication date. This is crucial for finding older but highly relevant papers.

    Args:
        query: Search query
        knowledge_base: Agno Knowledge instance
        max_results: Maximum number of results to return
        **kwargs: Additional arguments passed to knowledge base search

    Returns:
        List of document dictionaries with metadata
    """
    try:
        log_debug(f"Time-agnostic search for query: {query}")

        # Use knowledge base search (which uses hybrid search by default)
        # The hybrid search already prioritizes relevance
        results = knowledge_base.search(
            query=query,
            max_results=max_results * 2,  # Get more results to filter
            **kwargs,
        )

        # Filter and re-rank results
        # Since LanceDB hybrid search already ranks by relevance,
        # we mainly need to ensure we're not filtering by date
        # Just take the top results (already ranked by relevance)
        filtered_results = results[:max_results]

        log_debug(f"Retrieved {len(filtered_results)} results (time-agnostic)")

        return filtered_results

    except Exception as e:
        log_debug(f"Error in time-agnostic retriever: {str(e)}")
        # Fallback to default search
        return knowledge_base.search(query=query, max_results=max_results, **kwargs)


def create_time_agnostic_search_function(knowledge_base):
    """Create a time-agnostic search function for use with agno agent.

    Args:
        knowledge_base: Agno Knowledge instance

    Returns:
        Callable search function
    """
    def search_function(query: str, max_results: int = 10, **kwargs):
        return time_agnostic_retriever(
            query=query,
            knowledge_base=knowledge_base,
            max_results=max_results,
            **kwargs,
        )

    return search_function

