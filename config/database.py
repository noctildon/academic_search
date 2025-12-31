"""Database configurations."""

import os
import asyncio
from typing import Literal
from agno.db.sqlite import AsyncSqliteDb
from agno.knowledge.knowledge import Knowledge
from agno.knowledge.embedder.openai import OpenAIEmbedder
from agno.vectordb.lancedb import LanceDb, SearchType


def get_memories_db() -> AsyncSqliteDb:
    """Get the SQLite memories database."""
    memories_db: AsyncSqliteDb = AsyncSqliteDb(db_file="data/memories.db")

    try:
        loop = asyncio.get_running_loop()
        # If event loop is already running, schedule the coroutine
        loop.create_task(memories_db.clear_memories())
    except RuntimeError:
        # No event loop running, create one
        asyncio.run(memories_db.clear_memories())

    return memories_db


def get_embedder(choice: Literal['openrouter', 'github'] = 'openrouter') -> OpenAIEmbedder:
    """Get the embedder model for vector DB."""
    if choice == 'openrouter':
        return OpenAIEmbedder(
            id="openai/text-embedding-3-small",
            api_key=os.getenv("OPENROUTER_API_KEY"),
            base_url="https://openrouter.ai/api/v1",
        )

    elif choice == 'github':
        return OpenAIEmbedder(
            id="text-embedding-3-small",
            api_key=os.getenv("GITHUB_TOKEN"),
            base_url="https://models.github.ai/inference",
        )

    else:
        raise ValueError(f"Unknown embedder choice: {choice}")


def get_knowledge_base() -> Knowledge:
    """Get the LanceDB knowledge base."""
    embedder: OpenAIEmbedder = get_embedder()

    return Knowledge(
        vector_db=LanceDb(
            uri="data/lancedb",
            table_name="knowledge",
            search_type=SearchType.hybrid,
            embedder=embedder,
        )
    )
