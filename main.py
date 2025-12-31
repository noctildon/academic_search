"""Academic Search Agent OS - Main entry point.

This module orchestrates the academic research workflow by:
1. Validating API keys and environment
2. Initializing models and databases
3. Creating search and synthesis agents
4. Setting up the academic research workflow
5. Starting the AgentOS server
"""

from typing import Any
from agno.os import AgentOS
from agno.agent import Agent
from agno.db.sqlite import AsyncSqliteDb
from agno.knowledge.knowledge import Knowledge
from agno.models.openrouter import OpenRouter
from agno.workflow.workflow import Workflow
from config import (
    validate_environment,
    get_search_model,
    get_synthesis_model,
    get_memories_db,
    get_knowledge_base,
)
from agents import create_search_agent, create_synthesis_agent
from workflows import create_synthesis_step, create_academic_workflow

# Validate environment and API keys
validate_environment()

# Initialize models
search_model: OpenRouter = get_search_model()
synthesis_model: OpenRouter = get_synthesis_model()

# Initialize databases
memories_db: AsyncSqliteDb = get_memories_db()
knowledge_base: Knowledge = get_knowledge_base()

# Create agents
search_agent: Agent = create_search_agent(search_model, knowledge_base)
synthesis_agent: Agent = create_synthesis_agent(synthesis_model, memories_db, knowledge_base)

# Create workflow
synthesis_step: Any = create_synthesis_step(synthesis_agent, knowledge_base)
academic_workflow: Workflow = create_academic_workflow(search_agent, synthesis_step, memories_db)

# Create AgentOS instance
agent_os: AgentOS = AgentOS(
    id="academic-research-os",
    description="Academic Research AgentOS - Search and synthesize information from scholarly articles",
    workflows=[academic_workflow],
)

# Get the FastAPI app
app = agent_os.get_app()


if __name__ == "__main__":
    """
    Start the AgentOS server.

    Run with: uv run main.py
    Default port is 7777; change with port=... argument
    Visit os.agno.com and connect to this server
    """
    agent_os.serve(
        app="main:app",
        reload=True,
        host="0.0.0.0",
        timeout_keep_alive=75,
        ws_ping_interval=20,
        ws_ping_timeout=20
    )