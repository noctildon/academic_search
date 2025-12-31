"""Agent module for academic search system."""

from .instructions import SEARCH_AGENT_INSTRUCTIONS, SYNTHESIS_AGENT_INSTRUCTIONS
from .search_agent import create_search_agent
from .synthesis_agent import create_synthesis_agent

__all__ = [
    "SEARCH_AGENT_INSTRUCTIONS",
    "SYNTHESIS_AGENT_INSTRUCTIONS",
    "create_search_agent",
    "create_synthesis_agent",
]
