import os
import json
import asyncio
from typing import List, Dict, Any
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
from agno.utils.log import log_info, log_warning, log_error
from check_keys import validate_all_keys, print_validation_results
from tools import (
    ArticleRetrievalTool,
    SemanticScholarSearchTool,
    CitationGraphTool,
    format_citations_list,
    PaperIngester,
)

load_dotenv()

validation_results = validate_all_keys()
print_validation_results(validation_results)

# Check for critical failures
if not validation_results["openrouter"]["ok"]:
    raise ValueError("OpenRouter API key is invalid or not set. Please check your .env file.")

if not validation_results["github"]["ok"]:
    raise ValueError("GITHUB_TOKEN is not set. Please check your .env file.")

log_info("✓ API key validation complete")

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


# local memory DB
memories_db = AsyncSqliteDb(db_file="data/memories.db")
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
    # api_key=os.getenv("OPENROUTER_API_KEY"),
    api_key=os.getenv("GITHUB_TOKEN"),
    base_url="https://models.github.ai/inference",
)

# knowledge db
knowledge = Knowledge(
    vector_db=LanceDb(
        uri="data/lancedb",
        table_name="knowledge",
        search_type=SearchType.hybrid,
        embedder=embedder,
    )
)

# Initialize paper ingester for populating knowledge base
paper_ingester = PaperIngester(
    knowledge_base=knowledge,
    download_dir="data/papers"
)


def deduplicate_papers(papers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Deduplicate papers by normalized title, DOI, and arXiv ID.

    Args:
        papers: List of paper dictionaries

    Returns:
        List of unique papers
    """
    seen = set()
    unique_papers = []

    for paper in papers:
        # Create composite key from title, DOI, and arXiv ID
        title_key = paper.get("title", "").lower().strip()
        doi_key = paper.get("doi", "").lower().strip()
        arxiv_key = paper.get("arxiv_id", "").lower().strip()

        key = (title_key, doi_key, arxiv_key)

        if key not in seen and title_key:
            seen.add(key)
            unique_papers.append(paper)

    return unique_papers


# Initialize academic search tools
article_retrieval_tool = ArticleRetrievalTool(
    max_results_per_source=10,
    cache_ttl_hours=24,
)
semantic_scholar_tool = SemanticScholarSearchTool(
    api_key=os.getenv("SEMANTIC_SCHOLAR_API_KEY"),
    max_results=10,
)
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
    1. Use the article_retrieval tool to search across arXiv and Google Scholar concurrently
    2. Use semantic_scholar tool for advanced Semantic Scholar features
    3. Use citation_graph tool to find related papers through citation networks
    4. Prioritize relevance over recency - older papers can be highly relevant
    5. If a search returns few results, try:
       - Expanding the search query with synonyms or related terms
       - Using citation graph traversal to find related papers
       - Searching with different search terms
    6. Return comprehensive search results with:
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
    3. If information is insufficient or you need more specific details, you can:
       - Use article_retrieval tool to search for additional papers with specific queries
       - Use citation_graph tool to explore citation networks
       - Search the knowledge base for previously researched papers
    4. IMPORTANT: All tool responses include a "formatted_citations" field containing properly formatted APA citations.
       - ALWAYS use these formatted citations in your response instead of generic references
       - Reference specific papers using the exact citations from the "formatted_citations" field
       - Include the full citation text with URLs/DOIs at the end of your response
    5. Provide answers with three components:
        a) A clear summary of findings
        b) Direct quotes from papers when relevant and helpful
        c) Explicit citations from the "formatted_citations" field (NOT "Source from search results")
    6. Format your responses with:
        - Clear section headers using markdown
        - Numbered or bulleted lists for multiple findings
        - Properly formatted citations at the end (copy from "formatted_citations")
        - Source URLs or DOIs for each citation
    7. Be thorough but efficient - only do follow-up searches if truly needed for completeness
    """
)

# Search Agent - Fast model for tool execution
search_agent = Agent(
    name="SearchAgent",
    model=search_model,
    instructions=search_agent_instructions,
    tools=[
        article_retrieval_tool,  # Unified arXiv + Google Scholar search
        semantic_scholar_tool,    # Advanced Semantic Scholar features
        citation_graph_tool,      # Citation traversal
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
    tools=[
        article_retrieval_tool,  # Can do follow-up searches
        citation_graph_tool,     # Can explore citations
    ],
    search_knowledge=True,  # Enable knowledge base search
    enable_user_memories=True,
    read_chat_history=True,
    add_history_to_context=True,  # Add the previous session history to the context
    markdown=True,
    # debug_mode=False,  # Set to True for debugging
)

# Custom step function to format input for synthesis agent
async def synthesis_step(step_input: StepInput) -> StepOutput:
    """
    Custom step that formats the original query and search results for the synthesis agent.
    Also ingests top papers into the knowledge base and formats citations.

    Args:
        step_input: Contains the original query (input) and search results (previous_step_content)

    Returns:
        StepOutput with the synthesis agent's response
    """
    original_query = step_input.input
    search_results = step_input.previous_step_content or ""

    # Parse search results and process papers
    papers = []
    citations_section = ""

    try:
        results_data = json.loads(search_results)
        if isinstance(results_data, dict) and "results" in results_data:
            papers = results_data["results"]

            # Deduplicate papers at workflow level
            original_count = len(papers)
            papers = deduplicate_papers(papers)
            if len(papers) < original_count:
                log_info(f"Deduplicated papers: {original_count} → {len(papers)}")

            # Ingest top papers into knowledge base for future queries
            top_papers = papers[:5]  # Top 5 papers
            log_info(f"Ingesting {len(top_papers)} papers into knowledge base...")

            for paper in top_papers:
                try:
                    pdf_url = paper.get("pdf_url")
                    url = paper.get("url")

                    if pdf_url or url:
                        paper_ingester.add_paper_from_url(
                            url=pdf_url or url,
                            metadata={
                                "title": paper.get("title"),
                                "authors": paper.get("authors", []),
                                "year": paper.get("year"),
                                "abstract": paper.get("abstract"),
                                "source": paper.get("source"),
                            },
                            extract_full_text=bool(pdf_url),  # Only extract if PDF URL
                        )
                except Exception as e:
                    log_warning(f"Failed to ingest paper: {e}")

            # Generate formatted citations
            citations_section = format_citations_list(papers, style="apa")

    except json.JSONDecodeError as e:
        log_warning(f"Could not parse search results as JSON: {e}")
    except Exception as e:
        log_error(f"Error processing papers: {e}")

    # Format prompt for synthesis agent with citations
    if citations_section:
        synthesis_prompt = dedent(f"""
        Based on the following search results, provide a comprehensive answer to the research question.

        Research Question: {original_query}

        Search Results:
        {search_results}

        FORMATTED CITATIONS (use these in your response):
        {citations_section}

        Please synthesize this information into a well-structured answer, referencing the numbered citations above.
        """)
    else:
        synthesis_prompt = dedent(f"""
        Based on the following search results, provide a comprehensive answer to the research question.

        Research Question: {original_query}

        Search Results:
        {search_results}

        Please synthesize this information into a well-structured answer with proper citations.
        """)

    # Run synthesis agent and return result
    response = await synthesis_agent.arun(synthesis_prompt)
    return StepOutput(content=response.content)

# Academic Research Workflow - Chains search and synthesis agents
academic_workflow = Workflow(
    name="Academic Research Workflow",
    description="Search and synthesize information from scholarly articles",
    steps=[search_agent, synthesis_step],
    db=memories_db,
)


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