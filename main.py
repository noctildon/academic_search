import os
import asyncio
from dotenv import load_dotenv
from textwrap import dedent
from agno.agent import Agent
from agno.models.azure import AzureAIFoundry
from agno.models.openai import OpenAIChat
from agno.models.openrouter import OpenRouter
from agno.knowledge.knowledge import Knowledge
from agno.knowledge.embedder.openai import OpenAIEmbedder
from agno.db.sqlite import AsyncSqliteDb
from agno.vectordb.lancedb import LanceDb, SearchType
from agno.workflow.workflow import Workflow
from agno.workflow.types import StepInput, StepOutput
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
    api_key=os.getenv("GITHUB_TOKEN"),
    azure_endpoint="https://models.github.ai/inference"
)

# OpenRouter models - unified API for all providers
search_model = OpenRouter(
    id=os.getenv("SEARCH_MODEL_ID", "openai/gpt-4o-mini"),
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

synthesis_model = OpenRouter(
    id=os.getenv("SYNTHESIS_MODEL_ID", "openai/gpt-4o"),
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

# gemini balance
# chat_llm = OpenAIChat(
#     id="gemini-3-flash-preview",
#     api_key=os.getenv("GEMINI_BALANCE_TOKEN"), # ALLOWED_TOKENS env var in gemini balance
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
# Note: Embedder still uses OpenAI API, can be updated to use OpenRouter if needed
embedder = OpenAIEmbedder(
    id="text-embedding-3-small",
    api_key=os.getenv("OPENROUTER_API_KEY"),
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

# Search Agent Instructions - Focus on comprehensive search and retrieval
search_agent_instructions = dedent(
    """
    You are a specialized academic search agent. Your role is to find and retrieve relevant scholarly articles.
    When given a research query:
    1. Search across ALL available databases (arXiv, Google Scholar, Semantic Scholar)
    2. Use citation graph traversal to find related papers when needed
    3. Prioritize relevance over recency - older papers can be highly relevant
    4. If a search returns few results, try:
       - Expanding the search query with synonyms or related terms
       - Using citation graph traversal to find related papers
       - Searching across all three databases systematically
    5. Return comprehensive search results with:
       - Article titles, authors, abstracts
       - Source URLs or DOIs
       - Key findings or relevant quotes
       - Citation information
    """
)

# Synthesis Agent Instructions - Focus on analysis and answer generation
synthesis_agent_instructions = dedent(
    """
    You are an academic research synthesis agent. Your role is to analyze search results and generate comprehensive answers.

    You will receive search results from the Search Agent. These results contain information from multiple academic databases.

    When processing search results:
    1. Extract the original research question from the context
    2. Synthesize information from all the search results provided
    3. Provide answers with three components:
        a) A clear summary of findings
        b) Direct quotes from papers when relevant and helpful
        c) Formatted citations (APA style) with source links/DOIs
    4. Format your responses with:
        - Clear section headers using markdown
        - Numbered or bulleted lists for multiple findings
        - Properly formatted citations at the end
        - Source URLs or DOIs for each citation
    5. If the search results mention related papers or citations, you may search the knowledge base for additional context
    6. Store discovered papers in the knowledge base for future reference
    """
)

# Search Agent - Fast model for tool execution
search_agent = Agent(
    name="SearchAgent",
    model=search_model,
    instructions=search_agent_instructions,
    tools=[
        arxiv_tool,
        semantic_scholar_tool,
        google_scholar_tool,
        citation_graph_tool,
    ],
    markdown=True,
)

# Synthesis Agent - Powerful model for analysis and synthesis
synthesis_agent = Agent(
    name="SynthesisAgent",
    model=synthesis_model,
    db=memories_db,
    knowledge=knowledge,
    instructions=synthesis_agent_instructions,
    search_knowledge=True,  # Enable knowledge base search
    enable_user_memories=True,
    read_chat_history=True,
    add_history_to_context=True,  # Add the previous session history to the context
    markdown=True,
)

# Custom step function to format input for synthesis agent
def synthesis_step(step_input: StepInput) -> StepOutput:
    """
    Custom step that formats the original query and search results for the synthesis agent.

    Args:
        step_input: Contains the original query (input) and search results (previous_step_content)

    Returns:
        StepOutput with the synthesis agent's response
    """
    original_query = step_input.input
    search_results = step_input.previous_step_content or ""

    # Format prompt for synthesis agent with both original query and search results
    synthesis_prompt = dedent(f"""
    Based on the following search results, provide a comprehensive answer to the research question.

    Research Question: {original_query}

    Search Results:
    {search_results}

    Please synthesize this information into a well-structured answer with proper citations.
    """)

    # Run synthesis agent and return result
    response = synthesis_agent.run(synthesis_prompt)
    return StepOutput(content=response.content)

# Academic Research Workflow - Chains search and synthesis agents
academic_workflow = Workflow(
    name="Academic Research Workflow",
    description="Search and synthesize information from scholarly articles",
    steps=[search_agent, synthesis_step],
    db=memories_db,
)

# agent OS
agent_os = AgentOS(
    id="academic-research-os",
    description="Academic Research AgentOS - Search and synthesize information from scholarly articles",
    workflows=[academic_workflow],
)

app = agent_os.get_app()


if __name__ == "__main__":
    # run "uv run main:app" to start the server
    # Default port is 7777; change with port=...
    agent_os.serve(app="main:app", reload=True)