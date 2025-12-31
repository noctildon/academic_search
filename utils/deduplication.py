"""Paper deduplication utilities."""

from typing import List, Dict, Any


def deduplicate_papers(papers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Deduplicate papers by normalized title, DOI, and arXiv ID.

    Args:
        papers: List of paper dictionaries

    Returns:
        List of unique papers
    """
    seen = set()
    unique_papers = []

    for paper in papers:
        # Create composite key from title, DOI, and arXiv ID
        title_key = paper.get("title", "").lower().strip()
        doi_key = paper.get("doi", "").lower().strip()
        arxiv_key = paper.get("arxiv_id", "").lower().strip()

        key = (title_key, doi_key, arxiv_key)

        if key not in seen and title_key:
            seen.add(key)
            unique_papers.append(paper)

    return unique_papers
