"""Search agent configuration."""

import os
from typing import Any
from agno.agent import Agent
from agno.models.openrouter import OpenRouter
from agno.knowledge.knowledge import Knowledge
from tools import (
    ArticleRetrievalTool,
    SemanticScholarSearchTool,
    CitationGraphTool,
)
from .instructions import SEARCH_AGENT_INSTRUCTIONS


def create_search_agent(model: OpenRouter, knowledge_base: Knowledge) -> Agent:
    """Create and configure the search agent.

    Args:
        model: The LLM model to use for the search agent
        knowledge_base: Knowledge base for checking existing articles

    Returns:
        Configured Agent instance for search operations
    """
    # Initialize academic search tools
    article_retrieval_tool: ArticleRetrievalTool = ArticleRetrievalTool(
        max_results_per_source=10,
        cache_ttl_hours=24,
    )
    semantic_scholar_tool: SemanticScholarSearchTool = SemanticScholarSearchTool(
        api_key=os.getenv("SEMANTIC_SCHOLAR_API_KEY"),
        max_results=10,
    )
    citation_graph_tool: CitationGraphTool = CitationGraphTool(
        api_key=os.getenv("SEMANTIC_SCHOLAR_API_KEY"),
        max_depth=2,
        max_papers_per_level=10,
    )

    return Agent(
        name="SearchAgent",
        model=model,
        knowledge=knowledge_base,
        instructions=SEARCH_AGENT_INSTRUCTIONS,
        tools=[
            article_retrieval_tool,  # Unified arXiv + Google Scholar search
            semantic_scholar_tool,    # Advanced Semantic Scholar features
            citation_graph_tool,      # Citation traversal
        ],
        search_knowledge=True,  # Enable knowledge base search to check existing articles first
        markdown=False,  # Return raw JSON, not markdown
    )
