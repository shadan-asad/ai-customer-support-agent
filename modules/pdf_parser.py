"""
PDF Parser Module.
Parses FAQ PDF documents, extracts text, and splits into overlapping chunks
for embedding and retrieval.
"""

import re
import logging
from dataclasses import dataclass

import fitz  # PyMuPDF

from config import CHUNK_SIZE, CHUNK_OVERLAP

logger = logging.getLogger(__name__)


@dataclass
class DocumentChunk:
    """Represents a chunk of text extracted from a PDF document."""
    chunk_id: int
    text: str
    page_number: int
    source_file: str


def extract_text_from_pdf(pdf_path: str) -> list[dict]:
    """
    Extract text from a PDF file page-by-page.
    
    Args:
        pdf_path: Path to the PDF file.
    
    Returns:
        List of dicts with 'page_number' and 'text' keys.
    """
    pages = []
    try:
        doc = fitz.open(pdf_path)
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text("text")
            if text.strip():
                pages.append({
                    "page_number": page_num + 1,
                    "text": text.strip()
                })
        doc.close()
        logger.info(f"Extracted text from {len(pages)} pages in '{pdf_path}'.")
    except Exception as e:
        logger.error(f"Failed to parse PDF '{pdf_path}': {e}")
        raise
    return pages


def _split_into_qa_blocks(full_text: str) -> list[str]:
    """
    Attempt to split text into Q&A blocks by detecting question patterns.
    Falls back to paragraph splitting if no patterns found.
    """
    # Pattern: lines that end with '?' or start with common FAQ markers
    qa_pattern = re.compile(
        r'(?=(?:^|\n)(?:[A-Z][^\n]*\?\s*))',
        re.MULTILINE
    )
    
    blocks = qa_pattern.split(full_text)
    blocks = [b.strip() for b in blocks if b.strip()]
    
    if len(blocks) <= 1:
        # Fallback: split by double newlines (paragraphs)
        blocks = [b.strip() for b in full_text.split("\n\n") if b.strip()]
    
    return blocks


def create_chunks(
    pages: list[dict],
    source_file: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP
) -> list[DocumentChunk]:
    """
    Split extracted pages into overlapping text chunks.
    
    Uses smart Q&A-aware splitting first, then falls back to character-level
    chunking for blocks that are too large.
    
    Args:
        pages: Output from extract_text_from_pdf().
        source_file: Name of the source PDF.
        chunk_size: Maximum characters per chunk.
        chunk_overlap: Overlap between consecutive chunks.
    
    Returns:
        List of DocumentChunk objects.
    """
    chunks = []
    chunk_id = 0
    
    for page_info in pages:
        page_num = page_info["page_number"]
        page_text = page_info["text"]
        
        # First, try to split into Q&A blocks
        qa_blocks = _split_into_qa_blocks(page_text)
        
        for block in qa_blocks:
            if len(block) <= chunk_size:
                chunks.append(DocumentChunk(
                    chunk_id=chunk_id,
                    text=block,
                    page_number=page_num,
                    source_file=source_file
                ))
                chunk_id += 1
            else:
                # Further split large blocks with overlap
                start = 0
                while start < len(block):
                    end = start + chunk_size
                    chunk_text = block[start:end]
                    chunks.append(DocumentChunk(
                        chunk_id=chunk_id,
                        text=chunk_text.strip(),
                        page_number=page_num,
                        source_file=source_file
                    ))
                    chunk_id += 1
                    start += chunk_size - chunk_overlap
    
    logger.info(f"Created {len(chunks)} chunks from '{source_file}'.")
    return chunks


def parse_pdf(pdf_path: str) -> list[DocumentChunk]:
    """
    Full pipeline: Parse PDF → Extract text → Create chunks.
    
    Args:
        pdf_path: Path to the PDF file.
    
    Returns:
        List of DocumentChunk objects ready for embedding.
    """
    pages = extract_text_from_pdf(pdf_path)
    source_file = pdf_path.split("/")[-1]
    return create_chunks(pages, source_file)
