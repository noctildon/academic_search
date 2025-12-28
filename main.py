import os
from dotenv import load_dotenv
from agno.agent import Agent
from agno.models.azure import AzureAIFoundry
from agno.knowledge.knowledge import Knowledge
from agno.knowledge.embedder.openai import OpenAIEmbedder
from agno.db.sqlite import AsyncSqliteDb
from agno.vectordb.lancedb import LanceDb, SearchType
from agno.os import AgentOS


load_dotenv()

# chat LLM
chat_llm = AzureAIFoundry(
    id="mistral-ai/mistral-medium-2505",
    api_key=os.environ["GITHUB_TOKEN"],
    azure_endpoint="https://models.github.ai/inference",
)

# local memory DB
memories_db = AsyncSqliteDb(db_file="data/memories.db")
memories_db.clear_memories()

# embedder for vector DB
embedder = OpenAIEmbedder(
    id="text-embedding-3-small",
    api_key=os.environ["GITHUB_TOKEN"],
    base_url="https://models.github.ai/inference",
)

# knowledge db
knowledge = Knowledge(
    vector_db=LanceDb(
        uri="data/lancedb",
        table_name="knowledge",
        search_type=SearchType.hybrid,
        embedder=embedder,
    ),
)

# TODO: find good contents to add
# knowledge.add_content(
#     url="https://example.com"
# )


# agent
assistant = Agent(
    name="Assistant",
    model=chat_llm,
    db=memories_db,
    knowledge=knowledge,
    instructions=["You are a helpful AI assistant."],
    tools=[],
    enable_user_memories=True,
    read_chat_history=True,
    add_history_to_context=True, # Add the previous session history to the context
    markdown=True,
)

# agent OS
agent_os = AgentOS(
    id="my-first-os",
    description="My first AgentOS",
    agents=[assistant],
)

app = agent_os.get_app()


if __name__ == "__main__":
    # run "uv run main:app" to start the server
    # Default port is 7777; change with port=...
    agent_os.serve(app="main:app", reload=True)