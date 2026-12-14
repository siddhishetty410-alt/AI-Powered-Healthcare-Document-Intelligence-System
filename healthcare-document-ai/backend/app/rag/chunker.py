"""
DocuMind AI — Document Chunker
---------------------------------
Splits long text into overlapping chunks for embedding.

Why chunk?
  Embedding models have a maximum token limit (usually 256-512 tokens).
  Long documents must be split before embedding.
  Overlap between chunks ensures that information near chunk boundaries
  is not lost — the same sentence may appear in two adjacent chunks.

Why overlap?
  If a relevant sentence is split across a chunk boundary, overlap
  ensures at least one chunk contains the full sentence.
"""

from dataclasses import dataclass
import re


@dataclass
class TextChunk:
    """A single chunk of text with its source metadata."""
    chunk_id: str
    document_id: str
    source_filename: str
    page_number: int
    chunk_index: int
    text: str
    start_char: int
    end_char: int


def split_into_sentences(text: str) -> list[str]:
    """Split text into sentences using basic punctuation rules."""
    # Split on period/exclamation/question followed by whitespace and uppercase
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
    return [s.strip() for s in sentences if s.strip()]


def chunk_text(
    text: str,
    document_id: str,
    source_filename: str,
    page_number: int = 1,
    chunk_size: int = 512,
    chunk_overlap: int = 50,
) -> list[TextChunk]:
    """
    Split text into overlapping chunks.

    Strategy: character-level sliding window.
    For more sophisticated chunking, sentence-aware splitting could be added.

    Args:
        text: Full document text.
        document_id: ID of the source document.
        source_filename: Original filename.
        page_number: Page number (for multi-page documents).
        chunk_size: Maximum characters per chunk.
        chunk_overlap: Characters of overlap between adjacent chunks.

    Returns:
        List of TextChunk objects.
    """
    if not text.strip():
        return []

    chunks = []
    start = 0
    chunk_index = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)

        # Try to end at a word boundary
        if end < text_len:
            last_space = text.rfind(" ", start, end)
            if last_space > start:
                end = last_space

        chunk_text_content = text[start:end].strip()
        if chunk_text_content:
            chunk_id = f"{document_id}_p{page_number}_c{chunk_index}"
            chunks.append(TextChunk(
                chunk_id=chunk_id,
                document_id=document_id,
                source_filename=source_filename,
                page_number=page_number,
                chunk_index=chunk_index,
                text=chunk_text_content,
                start_char=start,
                end_char=end,
            ))
            chunk_index += 1

        # Move forward with overlap
        start = end - chunk_overlap
        if start <= 0 or start >= text_len:
            break

    return chunks


def chunk_document_pages(
    page_texts: list[str],
    document_id: str,
    source_filename: str,
    chunk_size: int = 512,
    chunk_overlap: int = 50,
) -> list[TextChunk]:
    """
    Chunk a multi-page document, maintaining page information.

    Args:
        page_texts: List of text strings, one per page.
        document_id: Source document ID.
        source_filename: Original filename.
        chunk_size: Characters per chunk.
        chunk_overlap: Overlap between chunks.

    Returns:
        All chunks from all pages.
    """
    all_chunks: list[TextChunk] = []
    for page_num, page_text in enumerate(page_texts, start=1):
        page_chunks = chunk_text(
            text=page_text,
            document_id=document_id,
            source_filename=source_filename,
            page_number=page_num,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        all_chunks.extend(page_chunks)
    return all_chunks
