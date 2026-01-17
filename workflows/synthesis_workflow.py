"""Synthesis workflow implementation."""

import json
from textwrap import dedent
from typing import Callable, Awaitable, List, Dict, Any
from agno.agent import Agent
from agno.knowledge.knowledge import Knowledge
from agno.workflow.workflow import Workflow
from agno.workflow.types import StepInput, StepOutput
from agno.utils.log import log_info, log_warning, log_error
from agno.db.sqlite import AsyncSqliteDb
from tools import format_citations_list, PaperIngester
from utils import deduplicate_papers


def smart_json_repair(truncated_json: str) -> str:
    """Attempt to repair truncated JSON by analyzing structure.

    Tracks the order of opening brackets/braces and closes them in reverse order.
    Also checks if we're in a string to determine what closing characters are needed.

    Args:
        truncated_json: The potentially truncated JSON string

    Returns:
        Repaired JSON string
    """
    # Track the order of opening structures (True for '{', False for '[')
    open_structures = []
    in_string = False
    escape_next = False
    
    # Scan through the JSON to track opening order
    for char in truncated_json:
        if escape_next:
            escape_next = False
            continue
        
        if char == '\\':
            escape_next = True
            continue
        
        if char == '"' and not escape_next:
            in_string = not in_string
            continue
        
        # Only track structure outside of strings
        if not in_string:
            if char == '{':
                open_structures.append(True)  # True = brace
            elif char == '[':
                open_structures.append(False)  # False = bracket
            elif char == '}':
                if open_structures and open_structures[-1] is True:
                    open_structures.pop()
            elif char == ']':
                if open_structures and open_structures[-1] is False:
                    open_structures.pop()
    
    # Check if we're still in a string (odd number of unescaped quotes)
    in_string = truncated_json.count('"') % 2 == 1
    
    # Build repair string: close in reverse order of opening
    repair = ""
    if in_string:
        repair += '"'
    
    # Close structures in reverse order (LIFO - Last In First Out)
    for is_brace in reversed(open_structures):
        repair += '}' if is_brace else ']'
    
    return truncated_json.rstrip() + repair


def repair_json_with_library(truncated_json: str) -> str:
    """Attempt to repair JSON using json-repair library if available.

    Args:
        truncated_json: The potentially truncated JSON string

    Returns:
        Repaired JSON string, or original if library unavailable
    """
    try:
        from json_repair import repair_json
        return repair_json(truncated_json)
    except ImportError:
        return None


def create_synthesis_step(synthesis_agent: Agent, knowledge_base: Knowledge) -> Callable[[StepInput], Awaitable[StepOutput]]:
    """Create the synthesis step function.

    Args:
        synthesis_agent: The synthesis agent instance
        knowledge_base: The knowledge base for storing papers

    Returns:
        Async function for synthesis step
    """
    # Initialize paper ingester
    paper_ingester: PaperIngester = PaperIngester(
        knowledge_base=knowledge_base,
        download_dir="data/papers"
    )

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

        original_query: str = step_input.input
        search_results: str = step_input.previous_step_content or ""

        # Validate JSON before saving
        is_valid_json: bool = False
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

            # Strategy 1: Try json-repair library if available
            repaired = repair_json_with_library(search_results)
            if repaired:
                try:
                    json.loads(repaired)
                    search_results = repaired
                    log_info("✓ [synthesis_step] Successfully repaired JSON using json-repair library")
                except Exception:
                    repaired = None

            # Strategy 2: Fall back to smart repair based on structure analysis
            if not repaired:
                search_results_repaired = smart_json_repair(search_results)
                try:
                    json.loads(search_results_repaired)
                    search_results = search_results_repaired
                    open_braces = search_results.count('{') - search_results.count('}')
                    open_brackets = search_results.count('[') - search_results.count(']')
                    in_string = search_results.count('"') % 2 == 1
                    log_info(f"✓ [synthesis_step] Successfully repaired JSON (braces: {open_braces}, brackets: {open_brackets}, in_string: {in_string})")
                except Exception as e:
                    log_error("❌ [synthesis_step] Could not repair JSON - proceeding with truncated data")
                    log_error(f"❌ [synthesis_step] Repair error: {e}")

        log_info(f"📋 [synthesis_step] Original query: {original_query}")
        log_info(f"📊 [synthesis_step] Search results length: {len(search_results)} characters")
        log_info(f"📄 [synthesis_step] First 500 chars of search results: {search_results[:500]}")
        log_info(f"📄 [synthesis_step] Last 500 chars of search results: {search_results[-500:]}")

        # Parse search results and process papers
        papers: List[Dict[str, Any]] = []
        citations_section: str = ""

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

                # Check which papers are already downloaded
                already_downloaded = [p for p in top_papers if p.get("downloaded", False)]
                need_download = [p for p in top_papers if not p.get("downloaded", False)]

                if already_downloaded:
                    log_info(f"📦 [synthesis_step] {len(already_downloaded)} papers already downloaded locally")
                if need_download:
                    log_info(f"📥 [synthesis_step] Ingesting {len(need_download)} new papers into knowledge base...")
                else:
                    log_info("✓ [synthesis_step] All top papers already available locally")

                # Run ingestion concurrently for better performance
                import asyncio
                async def ingest_paper(paper):
                    """Helper function to ingest a single paper."""
                    try:
                        pdf_url = paper.get("pdf_url")
                        url = paper.get("url")
                        already_downloaded = paper.get("downloaded", False)

                        if pdf_url or url:
                            # Run blocking I/O in thread pool to avoid blocking event loop
                            loop = asyncio.get_event_loop()
                            result = await loop.run_in_executor(
                                None,  # Use default ThreadPoolExecutor
                                lambda: paper_ingester.add_paper_from_url(
                                    url=pdf_url or url,
                                    metadata={
                                        "title": paper.get("title"),
                                        "authors": paper.get("authors", []),
                                        "year": paper.get("year"),
                                        "abstract": paper.get("abstract"),
                                        "source": paper.get("source"),
                                        "doi": paper.get("doi"),
                                        "citation_count": paper.get("citation_count", 0),
                                        "reference_count": paper.get("reference_count", 0),
                                        "venue": paper.get("venue"),
                                        "publication_types": paper.get("publication_types", []),
                                        "arxiv_id": paper.get("arxiv_id"),
                                        "paper_id": paper.get("paper_id"),
                                    },
                                    extract_full_text=bool(pdf_url),
                                )
                            )
                            status = "✓" if result else "⚠️"
                            action = "Used existing" if already_downloaded else "Ingested"
                            log_info(f"{status} [synthesis_step] {action}: {paper.get('title', 'Unknown')[:50]}...")
                    except Exception as e:
                        log_warning(f"⚠️  [synthesis_step] Failed to ingest paper '{paper.get('title', 'Unknown')[:50]}': {e}")

                # Ingest all papers concurrently
                await asyncio.gather(*[ingest_paper(paper) for paper in top_papers], return_exceptions=True)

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

    return synthesis_step


def create_academic_workflow(search_agent: Agent, synthesis_step: Callable[[StepInput], Awaitable[StepOutput]], memories_db: AsyncSqliteDb) -> Workflow:
    """Create the academic research workflow.

    Args:
        search_agent: The search agent instance
        synthesis_step: The synthesis step function
        memories_db: Database for storing workflow memories

    Returns:
        Configured Workflow instance
    """
    return Workflow(
        name="Academic Research Workflow",
        description="Search and synthesize information from scholarly articles",
        steps=[search_agent, synthesis_step],
        db=memories_db,
    )
