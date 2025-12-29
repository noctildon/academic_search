import os
import asyncio
from dotenv import load_dotenv
from textwrap import dedent
from agno.agent import Agent
from agno.models.azure import AzureAIFoundry
from agno.models.openai import OpenAIChat
from agno.knowledge.knowledge import Knowledge
from agno.knowledge.embedder.openai import OpenAIEmbedder
from agno.db.sqlite import AsyncSqliteDb
from agno.vectordb.lancedb import LanceDb, SearchType
from agno.os import AgentOS
from tools import (
    ArxivSearchTool,
    SemanticScholarSearchTool,
    GoogleScholarSearchTool,
    CitationGraphTool,
)

load_dotenv()


# github models
chat_llm = AzureAIFoundry(
    id="mistral-ai/mistral-medium-2505",
    api_key=os.environ["GITHUB_TOKEN"],
    azure_endpoint="https://models.github.ai/inference",
)

# gemini balance
# chat_llm = OpenAIChat(
#     id="gemini-3-flash-preview",
#     api_key=os.environ["GEMINI_BALANCE_TOKEN"], # ALLOWED_TOKENS env var in gemini balance
#     base_url="http://localhost:8000/v1",  # gemini balance must be up
# )


# local memory DB
memories_db = AsyncSqliteDb(db_file="data/memories.db")
# Clear memories on startup
try:
    loop = asyncio.get_running_loop()
    # If event loop is already running, schedule the coroutine
    loop.create_task(memories_db.clear_memories())
except RuntimeError:
    # No event loop running, create one
    asyncio.run(memories_db.clear_memories())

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


# Initialize academic search tools
arxiv_tool = ArxivSearchTool(max_results=10, sort_by="relevance")
semantic_scholar_tool = SemanticScholarSearchTool(
    api_key=os.getenv("SEMANTIC_SCHOLAR_API_KEY"),
    max_results=10,
)
google_scholar_tool = GoogleScholarSearchTool(max_results=10)
citation_graph_tool = CitationGraphTool(
    api_key=os.getenv("SEMANTIC_SCHOLAR_API_KEY"),
    max_depth=2,
    max_papers_per_level=10,
)

# Academic research agent instructions
academic_instructions = dedent(
    """
    You are an academic research assistant specializing in finding and synthesizing information from scholarly articles.
    Your primary goal is to answer research questions by searching multiple academic databases and providing well-sourced answers.
    When answering questions:
    1. Always search multiple academic databases (arXiv, Google Scholar, Semantic Scholar) before answering
    2. For topics with sparse or older literature, use citation graph traversal to find related papers
    3. Prioritize relevance over recency when ranking search results - older papers can be highly relevant
    4. Provide answers with three components:
        a) A clear summary of findings
        b) Direct quotes from papers when relevant and helpful
        c) Formatted citations (APA style) with source links/DOIs
    5. When you find relevant papers, consider:
        - Following citation chains to find foundational or related work
        - Storing discovered papers in the knowledge base for future reference
        - Synthesizing information from multiple sources
    6. Format your responses with:
        - Clear section headers using markdown
        - Numbered or bulleted lists for multiple findings
        - Properly formatted citations at the end
        - Source URLs or DOIs for each citation
    7. If a search returns few results, try:
        - Expanding the search query with synonyms or related terms
        - Using citation graph traversal to find related papers
        - Searching across all three databases (arXiv, Google Scholar, Semantic Scholar)
    """
)

# agent
assistant = Agent(
    name="AcademicResearchAssistant",
    model=chat_llm,
    db=memories_db,
    knowledge=knowledge,
    instructions=academic_instructions,
    tools=[
        arxiv_tool,
        semantic_scholar_tool,
        google_scholar_tool,
        citation_graph_tool,
    ],
    search_knowledge=True,  # Enable knowledge base search
    enable_user_memories=True,
    read_chat_history=True,
    add_history_to_context=True, # Add the previous session history to the context
    markdown=True,
)

# agent OS
agent_os = AgentOS(
    id="academic-research-os",
    description="Academic Research AgentOS - Search and synthesize information from scholarly articles",
    agents=[assistant],
)

app = agent_os.get_app()


if __name__ == "__main__":
    # run "uv run main:app" to start the server
    # Default port is 7777; change with port=...
    agent_os.serve(app="main:app", reload=True)