"""Synthesis agent configuration."""

import os
from typing import Any
from agno.agent import Agent
from agno.models.openrouter import OpenRouter
from agno.db.sqlite import AsyncSqliteDb
from agno.knowledge.knowledge import Knowledge
from tools import ArticleRetrievalTool, CitationGraphTool
from .instructions import SYNTHESIS_AGENT_INSTRUCTIONS


def create_synthesis_agent(model: OpenRouter, memories_db: AsyncSqliteDb, knowledge_base: Knowledge) -> Agent:
    """Create and configure the synthesis agent.

    Args:
        model: The LLM model to use for synthesis
        memories_db: Database for storing memories
        knowledge_base: Knowledge base for document search

    Returns:
        Configured Agent instance for synthesis operations
    """
    # Initialize tools that synthesis agent can use for follow-up
    article_retrieval_tool: ArticleRetrievalTool = ArticleRetrievalTool(
        max_results_per_source=10,
        cache_ttl_hours=24,
    )
    citation_graph_tool: CitationGraphTool = CitationGraphTool(
        api_key=os.getenv("SEMANTIC_SCHOLAR_API_KEY"),
        max_depth=2,
        max_papers_per_level=10,
    )

    return Agent(
        name="SynthesisAgent",
        model=model,
        db=memories_db,
        knowledge=knowledge_base,
        instructions=SYNTHESIS_AGENT_INSTRUCTIONS,
        tools=[
            article_retrieval_tool,  # Can do follow-up searches
            citation_graph_tool,     # Can explore citations
        ],
        search_knowledge=True,  # Enable knowledge base search
        enable_user_memories=True,
        read_chat_history=True,
        add_history_to_context=True,  # Add the previous session history to the context
        markdown=True,
    )
