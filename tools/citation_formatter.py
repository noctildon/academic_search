"""Citation formatting utilities for academic papers."""

from typing import Dict, Any, Optional, List


def format_apa_citation(paper: Dict[str, Any]) -> str:
    """Format a paper citation in APA style.

    Args:
        paper: Dictionary containing paper metadata

    Returns:
        Formatted APA citation string
    """
    # Extract authors
    authors = paper.get("authors", [])
    if isinstance(authors, list) and len(authors) > 0:
        if isinstance(authors[0], str):
            author_str = ", ".join(authors[:6])  # First 6 authors
            if len(authors) > 6:
                author_str += ", et al."
        elif isinstance(authors[0], dict):
            author_names = [a.get("name", "") for a in authors[:6]]
            author_str = ", ".join(author_names)
            if len(authors) > 6:
                author_str += ", et al."
        else:
            author_str = "Unknown"
    else:
        author_str = "Unknown"

    # Extract year
    year = paper.get("year") or paper.get("published", "").split("-")[0] if paper.get("published") else "n.d."

    # Extract title
    title = paper.get("title", "Untitled")

    # Extract venue/journal
    venue = paper.get("venue") or paper.get("journal") or paper.get("primary_category", "")

    # Extract DOI or URL
    doi = paper.get("doi", "")
    url = paper.get("url") or paper.get("pdf_url", "")

    # Format citation
    citation = f"{author_str} ({year}). {title}."

    if venue:
        citation += f" {venue}."

    if doi:
        citation += f" https://doi.org/{doi}"
    elif url:
        citation += f" {url}"

    return citation


def format_mla_citation(paper: Dict[str, Any]) -> str:
    """Format a paper citation in MLA style.

    Args:
        paper: Dictionary containing paper metadata

    Returns:
        Formatted MLA citation string
    """
    # Extract authors
    authors = paper.get("authors", [])
    if isinstance(authors, list) and len(authors) > 0:
        if isinstance(authors[0], str):
            author_str = ", ".join(authors[:2])  # First 2 authors
            if len(authors) > 2:
                author_str += ", et al."
        elif isinstance(authors[0], dict):
            author_names = [a.get("name", "") for a in authors[:2]]
            author_str = ", ".join(author_names)
            if len(authors) > 2:
                author_str += ", et al."
        else:
            author_str = "Unknown"
    else:
        author_str = "Unknown"

    title = paper.get("title", "Untitled")
    venue = paper.get("venue") or paper.get("journal", "")
    year = paper.get("year") or paper.get("published", "").split("-")[0] if paper.get("published") else "n.d."
    doi = paper.get("doi", "")
    url = paper.get("url") or paper.get("pdf_url", "")
    citation = f"{author_str}. \"{title}.\""

    if venue:
        citation += f" {venue},"

    citation += f" {year}."

    if doi:
        citation += f" doi:{doi}."
    elif url:
        citation += f" {url}."

    return citation


def format_citation(paper: Dict[str, Any], style: str = "apa") -> str:
    """Format a paper citation in the specified style.

    Args:
        paper: Dictionary containing paper metadata
        style: Citation style ("apa" or "mla", default "apa")

    Returns:
        Formatted citation string
    """
    if style.lower() == "mla":
        return format_mla_citation(paper)
    else:
        return format_apa_citation(paper)


def format_citations_list(papers: List[Dict[str, Any]], style: str = "apa") -> str:
    """Format a list of papers as citations.

    Args:
        papers: List of paper dictionaries
        style: Citation style ("apa" or "mla", default "apa")

    Returns:
        Formatted string with numbered citations
    """
    citations = []
    for i, paper in enumerate(papers, 1):
        citation = format_citation(paper, style=style)
        citations.append(f"{i}. {citation}")

    return "\n".join(citations)


def extract_quote_from_paper(paper: Dict[str, Any], context: str = "") -> Optional[str]:
    """Extract a relevant quote from paper content.

    Args:
        paper: Dictionary containing paper metadata and optionally content
        context: Context to help find relevant quote

    Returns:
        Relevant quote or None
    """
    # This is a placeholder - in a real implementation, you'd use
    # the paper's full text and extract relevant sentences
    abstract = paper.get("abstract") or paper.get("summary", "")
    if abstract:
        # Return first sentence or first 200 characters
        sentences = abstract.split(". ")
        if sentences:
            return sentences[0] + "."
        return abstract[:200] + "..."
    return None

