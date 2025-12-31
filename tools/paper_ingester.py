"""Paper ingestion utility for adding papers to knowledge base."""

import os
import json
import requests
import tempfile
from typing import Optional, Dict, Any, List
from pathlib import Path
from agno.utils.log import log_debug, log_error, log_info
from agno.knowledge.knowledge import Knowledge
from pypdf import PdfReader


class PaperIngester:
    """Utility class for ingesting academic papers into the knowledge base."""

    def __init__(self, knowledge_base: Knowledge, download_dir: Optional[str] = None) -> None:
        """Initialize paper ingester.

        Args:
            knowledge_base: Agno Knowledge instance to add papers to
            download_dir: Directory to store downloaded PDFs (default: temp directory)
        """
        self.knowledge_base: Knowledge = knowledge_base
        self.download_dir: str = download_dir or tempfile.mkdtemp(prefix="academic_papers_")
        Path(self.download_dir).mkdir(parents=True, exist_ok=True)

    def download_pdf(self, url: str, filename: Optional[str] = None) -> Optional[str]:
        """Download a PDF from a URL.

        Args:
            url: URL of the PDF to download
            filename: Optional filename to save as (default: derived from URL)

        Returns:
            Path to downloaded file, or None if download failed
        """
        try:
            if filename is None:
                # Extract filename from URL
                filename = url.split("/")[-1]
                if not filename.endswith(".pdf"):
                    filename = f"{filename}.pdf"

            filepath = os.path.join(self.download_dir, filename)

            # Check if file already exists
            if os.path.exists(filepath):
                log_info(f"✓ PDF already exists locally: {filepath}")
                return filepath

            log_debug(f"Downloading PDF from: {url}")

            response = requests.get(url, stream=True, timeout=30)
            response.raise_for_status()

            with open(filepath, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)

            log_info(f"Downloaded PDF to: {filepath}")
            return filepath

        except Exception as e:
            log_error(f"Error downloading PDF from {url}: {str(e)}")
            return None

    def extract_text_from_pdf(self, pdf_path: str) -> Dict[str, Any]:
        """Extract text and metadata from a PDF file.

        Args:
            pdf_path: Path to PDF file

        Returns:
            Dictionary with extracted text and metadata
        """
        try:
            log_debug(f"Extracting text from PDF: {pdf_path}")

            reader = PdfReader(pdf_path)
            text_parts = []
            metadata = {}

            # Extract metadata
            if reader.metadata:
                metadata = {
                    "title": reader.metadata.get("/Title", ""),
                    "author": reader.metadata.get("/Author", ""),
                    "subject": reader.metadata.get("/Subject", ""),
                    "creator": reader.metadata.get("/Creator", ""),
                    "producer": reader.metadata.get("/Producer", ""),
                }

            # Extract text from each page
            for i, page in enumerate(reader.pages):
                try:
                    page_text = page.extract_text()
                    if page_text.strip():
                        text_parts.append(page_text)
                except Exception as e:
                    log_error(f"Error extracting text from page {i}: {str(e)}")
                    continue

            full_text = "\n\n".join(text_parts)

            return {
                "text": full_text,
                "metadata": metadata,
                "num_pages": len(reader.pages),
            }

        except Exception as e:
            log_error(f"Error extracting text from PDF {pdf_path}: {str(e)}")
            return {"text": "", "metadata": {}, "num_pages": 0}

    def add_paper_from_url(
        self,
        url: str,
        metadata: Optional[Dict[str, Any]] = None,
        extract_full_text: bool = True,
    ) -> bool:
        """Add a paper to the knowledge base from a URL.

        Args:
            url: URL of the paper (PDF or webpage)
            metadata: Additional metadata to store (title, authors, year, etc.)
            extract_full_text: Whether to download and extract full text from PDF

        Returns:
            True if successful, False otherwise
        """
        try:
            # Check if paper already exists in knowledge base (skip duplicates)
            title = metadata.get("title") if metadata else None
            if title:
                # Search knowledge base for this title
                try:
                    search_results = self.knowledge_base.search(query=title, limit=1)
                    if search_results and len(search_results) > 0:
                        # Check if the title matches closely (case-insensitive)
                        existing_title = search_results[0].name if hasattr(search_results[0], 'name') else ""
                        if existing_title.lower().strip() == title.lower().strip():
                            log_info(f"✓ Paper already in knowledge base: {title[:60]}...")
                            return True
                except Exception as e:
                    log_debug(f"Could not search knowledge base: {e}")

            log_info(f"Adding paper from URL: {url}")

            if extract_full_text and url.endswith(".pdf"):
                # Download and extract PDF (will use existing file if already downloaded)
                pdf_path = self.download_pdf(url)
                if pdf_path:
                    extracted = self.extract_text_from_pdf(pdf_path)
                    text = extracted.get("text", "")
                    pdf_metadata = extracted.get("metadata", {})

                    # Merge metadata
                    if metadata:
                        pdf_metadata.update(metadata)

                    # Add to knowledge base with metadata
                    if text:
                        self.knowledge_base.add_content(
                            text_content=text,
                            metadata=pdf_metadata,
                        )
                        log_info(f"Successfully added paper from {url} to knowledge base")
                        return True
                    else:
                        log_error(f"No text extracted from PDF: {url}")
                        return False
                else:
                    log_error(f"Failed to download PDF: {url}")
                    return False
            else:
                # Add URL directly (agno will handle fetching)
                self.knowledge_base.add_content(url=url, metadata=metadata or {})
                log_info(f"Successfully added paper URL {url} to knowledge base")
                return True

        except Exception as e:
            log_error(f"Error adding paper from URL {url}: {str(e)}")
            return False

    def add_paper_from_arxiv_id(
        self,
        arxiv_id: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Add a paper to the knowledge base from an arXiv ID.

        Args:
            arxiv_id: arXiv paper ID (e.g., "2301.12345" or "cs.AI/2301.12345")
            metadata: Additional metadata to store

        Returns:
            True if successful, False otherwise
        """
        try:
            # Construct arXiv PDF URL
            # Remove 'arxiv:' prefix if present
            arxiv_id = arxiv_id.replace("arxiv:", "").strip()

            # Handle different arXiv ID formats
            if "/" in arxiv_id:
                # Format: cs.AI/2301.12345
                pdf_url = f"https://arxiv.org/pdf/{arxiv_id.split('/')[-1]}.pdf"
            else:
                # Format: 2301.12345
                pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"

            # Add arXiv metadata
            arxiv_metadata = {
                "arxiv_id": arxiv_id,
                "source": "arxiv",
                **(metadata or {}),
            }

            return self.add_paper_from_url(pdf_url, arxiv_metadata, extract_full_text=True)

        except Exception as e:
            log_error(f"Error adding paper from arXiv ID {arxiv_id}: {str(e)}")
            return False

    def add_paper_from_semantic_scholar_id(
        self,
        paper_id: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Add a paper to the knowledge base from a Semantic Scholar paper ID.

        Args:
            paper_id: Semantic Scholar paper ID
            metadata: Additional metadata to store (should include URL if available)

        Returns:
            True if successful, False otherwise
        """
        try:
            # Semantic Scholar metadata should include URL
            if metadata and "url" in metadata:
                url = metadata["url"]
                semantic_metadata = {
                    "semantic_scholar_id": paper_id,
                    "source": "semantic_scholar",
                    **(metadata or {}),
                }
                return self.add_paper_from_url(url, semantic_metadata, extract_full_text=True)
            else:
                log_error(f"No URL provided for Semantic Scholar paper {paper_id}")
                return False

        except Exception as e:
            log_error(f"Error adding paper from Semantic Scholar ID {paper_id}: {str(e)}")
            return False

    def add_papers_batch(
        self,
        papers: List[Dict[str, Any]],
    ) -> Dict[str, bool]:
        """Add multiple papers to the knowledge base.

        Args:
            papers: List of paper dictionaries, each with 'url' or 'arxiv_id' or 'paper_id'
                   and optional 'metadata'

        Returns:
            Dictionary mapping paper identifiers to success status
        """
        results = {}

        for paper in papers:
            identifier = None
            success = False

            if "url" in paper:
                identifier = paper["url"]
                success = self.add_paper_from_url(
                    paper["url"], metadata=paper.get("metadata")
                )
            elif "arxiv_id" in paper:
                identifier = paper["arxiv_id"]
                success = self.add_paper_from_arxiv_id(
                    paper["arxiv_id"], metadata=paper.get("metadata")
                )
            elif "paper_id" in paper:
                identifier = paper["paper_id"]
                success = self.add_paper_from_semantic_scholar_id(
                    paper["paper_id"], metadata=paper.get("metadata")
                )

            if identifier:
                results[identifier] = success

        return results

