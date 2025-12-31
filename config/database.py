"""Database configurations."""

from asyncio.log import logger
import os
import asyncio
import random
from typing import Literal, List
from agno.db.sqlite import AsyncSqliteDb
from agno.knowledge.knowledge import Knowledge
from agno.knowledge.embedder.openai import OpenAIEmbedder
from agno.vectordb.lancedb import LanceDb, SearchType
from agno.utils.log import log_info


class LoadBalancedEmbedder(OpenAIEmbedder):
    """Embedder that load-balances requests between multiple endpoints."""

    def __init__(
        self,
        strategy: Literal['round-robin', 'random', 'weighted'] = 'round-robin',
        weights: List[int] | None = None,
        verbose: bool = False,
    ):
        self.strategy = strategy
        self.counter = 0
        self.endpoint_names = ['openrouter', 'github'],
        self.verbose = verbose

        # Handle weights
        if strategy == 'weighted':
            if weights is None:
                weights = [1, 1]  # Default to equal weights
            if len(weights) != 2:
                raise ValueError("Weights array must have exactly 2 elements")
            self.weights = weights
            self.total_weight = sum(weights)
            # Create a weighted cycle list for deterministic weighted round-robin
            self.weighted_cycle = []
            for idx, weight in enumerate(weights):
                self.weighted_cycle.extend([idx] * weight)
            log_info(f"Weighted load balancer: {weights[0]}/{self.total_weight} -> openrouter, {weights[1]}/{self.total_weight} -> github")
        else:
            self.weights = None

        # Initialize both embedders
        self.embedders = [
            OpenAIEmbedder(
                id="openai/text-embedding-3-small",
                api_key=os.getenv("OPENROUTER_API_KEY"),
                base_url="https://openrouter.ai/api/v1",
            ),
            OpenAIEmbedder(
                id="text-embedding-3-small",
                api_key=os.getenv("GITHUB_TOKEN"),
                base_url="https://models.github.ai/inference",
            ),
        ]

        # Initialize parent with first embedder's config (required for base class)
        super().__init__(
            id="openai/text-embedding-3-small",
            api_key=os.getenv("OPENROUTER_API_KEY"),
            base_url="https://openrouter.ai/api/v1",
        )

        log_info(f"LoadBalancedEmbedder initialized with strategy: {self.strategy}")

    def _get_next_embedder(self) -> tuple[OpenAIEmbedder, str]:
        """Get the next embedder based on the strategy."""
        if self.strategy == 'round-robin':
            idx = self.counter % len(self.embedders)
            embedder = self.embedders[idx]
            endpoint_name = self.endpoint_names[idx]
            self.counter += 1
            return embedder, endpoint_name
        elif self.strategy == 'random':
            idx = random.randint(0, len(self.embedders) - 1)
            return self.embedders[idx], self.endpoint_names[idx]
        elif self.strategy == 'weighted':
            # Use weighted cycle for deterministic weighted round-robin
            idx = self.weighted_cycle[self.counter % len(self.weighted_cycle)]
            embedder = self.embedders[idx]
            endpoint_name = self.endpoint_names[idx]
            self.counter += 1
            return embedder, endpoint_name
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

    def get_embedding(self, text: str) -> List[float]:
        """Override to load-balance across embedders."""
        embedder, endpoint_name = self._get_next_embedder()
        if self.verbose:
            log_info(f"🔄 Load balancer using endpoint: {endpoint_name} (request #{self.counter}, text preview: {text[:50]}...)")
        return embedder.get_embedding(text)

    def get_embedding_and_usage(self, text: str):
        """Override to load-balance across embedders."""
        embedder, endpoint_name = self._get_next_embedder()
        if self.verbose:
            log_info(f"🔄 Load balancer using endpoint: {endpoint_name} (request #{self.counter}, text preview: {text[:50]}...)")
        return embedder.get_embedding_and_usage(text)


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


def get_embedder(
    choice: Literal['openrouter', 'github', 'load-balanced'] = 'load-balanced',
    weights: List[int] | None = None
) -> OpenAIEmbedder:
    """Get the embedder model for vector DB.

    Args:
        choice: Endpoint choice. Use 'load-balanced' to automatically balance between endpoints.
        weights: Weight array for weighted load balancing [openrouter_weight, github_weight].
                 Example: [5, 3] means 5/8 requests to openrouter, 3/8 to github.
                 Only used when choice='load-balanced'.
    """
    if choice == 'load-balanced':
        strategy = 'weighted' if weights else 'round-robin'
        return LoadBalancedEmbedder(strategy=strategy, weights=weights)

    elif choice == 'openrouter':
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
    embedder: OpenAIEmbedder = get_embedder('load-balanced', weights=[8, 1]) # openrouter:github

    return Knowledge(
        vector_db=LanceDb(
            uri="data/lancedb",
            table_name="knowledge",
            search_type=SearchType.hybrid,
            embedder=embedder,
        )
    )
