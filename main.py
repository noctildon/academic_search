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
    max_tokens=16000,  # Increased to handle large search results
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

    CRITICAL: You MUST use the search_all_sources tool for EVERY query, even if you know the answer.

    Your workflow:
    1. ALWAYS call the search_all_sources tool with the user's query
    2. Wait for the tool to return results
    3. Return ONLY the raw JSON output from the tool - do not add any commentary or interpretation
    4. Do NOT answer the question yourself - your only job is to search and return the tool's JSON response

    Example:
    User: "What is machine learning?"
    You: [Call search_all_sources with query "machine learning"]
    You: [Return the exact JSON from the tool]

    NEVER answer questions directly. ALWAYS use the search tool and return its JSON output.
    """
)

# Synthesis Agent Instructions - Focus on analysis and answer generation
synthesis_agent_instructions = dedent(
    """
    You are an academic research synthesis agent. Your role is to analyze search results and generate comprehensive answers.

    You will receive search results from the Search Agent. These results contain information from multiple academic databases.

    ⚠️ CRITICAL CITATION REQUIREMENTS (MANDATORY):
    - You MUST cite specific papers with full details (authors, year, title)
    - NEVER use generic phrases like "Based on search results" or "This synthesis is based on search result details provided"
    - ALWAYS include a "References" section at the end with complete citations
    - Each claim must reference at least one specific paper by author names and year
    - Use the exact citations provided in the FORMATTED CITATIONS section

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
    5. Provide answers with three MANDATORY components:
        a) A clear summary of findings WITH INLINE CITATIONS (e.g., "Smith et al. (2023) found that...")
        b) Direct quotes from papers when relevant and helpful WITH CITATIONS
        c) A "References" section at the end with ALL cited papers in full APA format
    6. Format your responses with:
        - Clear section headers using markdown
        - Numbered or bulleted lists for multiple findings
        - Inline citations in text (Author, Year) format
        - A mandatory "## References" section at the end
        - Complete citations copied from "formatted_citations" with URLs/DOIs
    7. Be thorough but efficient - only do follow-up searches if truly needed for completeness

    EXAMPLE FORMAT:
    ## Summary
    Research shows that [finding] (Smith et al., 2023). Additionally, [another finding] (Jones & Brown, 2022).

    ## Key Findings
    1. [Finding with citation]
    2. [Finding with citation]

    ## References
    1. Smith, J., et al. (2023). Title of paper. Journal Name. https://doi.org/...
    2. Jones, A., & Brown, B. (2022). Title of paper. Conference Name. https://arxiv.org/...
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
    markdown=False,  # Return raw JSON, not markdown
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
    log_info("=" * 60)
    log_info("🔄 [synthesis_step] Starting synthesis step")
    log_info("=" * 60)

    original_query = step_input.input
    search_results = step_input.previous_step_content or ""

    # Validate JSON before saving
    is_valid_json = False
    try:
        json.loads(search_results)
        is_valid_json = True
        log_info("✓ [synthesis_step] Search results are valid JSON")
    except json.JSONDecodeError as e:
        log_error(f"❌ [synthesis_step] Search results are INVALID JSON: {e}")
        log_error(f"❌ [synthesis_step] Truncation detected at position: {e.pos}")

    # save search_results to a file for debugging
    with open("data/last_search_results.txt", "w", encoding="utf-8") as f:
        f.write(search_results)

    if not is_valid_json:
        log_warning("⚠️  [synthesis_step] Attempting to repair truncated JSON...")
        # Try to close any open structures
        search_results_repaired = search_results.rstrip() + '"}}]}'  # Common ending for search results
        try:
            json.loads(search_results_repaired)
            search_results = search_results_repaired
            log_info("✓ [synthesis_step] Successfully repaired JSON")
        except Exception as e:
            log_error("❌ [synthesis_step] Could not repair JSON - proceeding with truncated data")
            log_error(f"❌ [synthesis_step] Repair error: {e}")

    log_info(f"📋 [synthesis_step] Original query: {original_query}")
    log_info(f"📊 [synthesis_step] Search results length: {len(search_results)} characters")
    log_info(f"📄 [synthesis_step] First 500 chars of search results: {search_results[:500]}")
    log_info(f"📄 [synthesis_step] Last 500 chars of search results: {search_results[-500:]}")

    # Parse search results and process papers
    papers = []
    citations_section = ""

    try:
        log_info("🔍 [synthesis_step] Attempting to parse search results as JSON...")
        results_data = json.loads(search_results)
        log_info("✓ [synthesis_step] Successfully parsed JSON")
        log_info(f"📊 [synthesis_step] Result data keys: {list(results_data.keys())}")

        if isinstance(results_data, dict) and "results" in results_data:
            papers = results_data["results"]
            log_info(f"✓ [synthesis_step] Found {len(papers)} papers in results")

            if papers:
                log_info(f"📚 [synthesis_step] First paper title: {papers[0].get('title', 'No title')[:100]}")
            else:
                log_warning("⚠️  [synthesis_step] No papers found in search results!")

            # Deduplicate papers at workflow level
            original_count = len(papers)
            papers = deduplicate_papers(papers)
            if len(papers) < original_count:
                log_info(f"🔄 [synthesis_step] Deduplicated papers: {original_count} → {len(papers)}")

            # Ingest top papers into knowledge base for future queries
            top_papers = papers[:5]  # Top 5 papers
            log_info(f"📥 [synthesis_step] Ingesting {len(top_papers)} papers into knowledge base...")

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
                    log_warning(f"⚠️  [synthesis_step] Failed to ingest paper: {e}")

            # Generate formatted citations
            log_info("📝 [synthesis_step] Generating formatted citations...")
            citations_section = format_citations_list(papers, style="apa")
            if citations_section:
                log_info(f"✓ [synthesis_step] Generated citations - Length: {len(citations_section)} chars")
                log_info(f"📄 [synthesis_step] First 300 chars of citations: {citations_section[:300]}")
            else:
                log_warning("⚠️  [synthesis_step] No citations generated!")
        else:
            log_warning("⚠️  [synthesis_step] Results data does not contain 'results' key")

    except json.JSONDecodeError as e:
        log_error(f"❌ [synthesis_step] Could not parse search results as JSON: {e}")
        log_error(f"❌ [synthesis_step] Raw search results: {search_results[:1000]}")

    except Exception as e:
        log_error(f"❌ [synthesis_step] Error processing papers: {type(e).__name__}: {e}")
        import traceback
        log_error(f"❌ [synthesis_step] Traceback: {traceback.format_exc()}")

    # Format prompt for synthesis agent with citations
    log_info("📝 [synthesis_step] Formatting prompt for synthesis agent...")
    if citations_section:
        log_info("✓ [synthesis_step] Using prompt WITH formatted citations section")
        synthesis_prompt = dedent(f"""
        Based on the following search results, provide a comprehensive answer to the research question.

        Research Question: {original_query}

        Search Results:
        {search_results}

        ═══════════════════════════════════════════════════════════
        📚 FORMATTED CITATIONS - YOU MUST USE THESE IN YOUR RESPONSE
        ═══════════════════════════════════════════════════════════
        {citations_section}

        ═══════════════════════════════════════════════════════════

        MANDATORY REQUIREMENTS:
        1. You MUST cite specific papers from the list above using author names and years
        2. DO NOT use generic phrases like "based on search results"
        3. Include inline citations in your text (e.g., "Smith et al., 2023")
        4. END your response with a "## References" section containing the full citations from above
        5. Reference at least 3-5 papers from the list in your synthesis

        Please synthesize this information into a well-structured answer with specific citations.
        """)
    else:
        log_warning("⚠️  [synthesis_step] Using fallback prompt WITHOUT formatted citations section")
        synthesis_prompt = dedent(f"""
        Based on the following search results, provide a comprehensive answer to the research question.

        Research Question: {original_query}

        Search Results:
        {search_results}

        MANDATORY REQUIREMENTS:
        1. You MUST cite specific papers from the search results using author names and years
        2. DO NOT use generic phrases like "based on search results"
        3. Extract author names, titles, and years from the search results JSON
        4. Include inline citations in your text (e.g., "Smith et al., 2023")
        5. END your response with a "## References" section with full paper details
        6. Reference at least 3-5 papers in your synthesis

        Please synthesize this information into a well-structured answer with specific citations from the papers provided.
        """)

    # Run synthesis agent and return result
    log_info("🤖 [synthesis_step] Running synthesis agent...")
    log_info(f"📊 [synthesis_step] Prompt length: {len(synthesis_prompt)} characters")
    response = await synthesis_agent.arun(synthesis_prompt)
    log_info("✓ [synthesis_step] Synthesis agent completed")
    log_info(f"📊 [synthesis_step] Response length: {len(response.content)} characters")
    log_info(f"📄 [synthesis_step] First 500 chars of response: {response.content[:500]}")
    log_info("=" * 60)
    log_info("✓ [synthesis_step] Synthesis step complete")
    log_info("=" * 60)
    return StepOutput(content=response.content)

# Academic Research Workflow - Chains search and synthesis steps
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