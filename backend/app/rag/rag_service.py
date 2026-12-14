"""
DocuMind AI — RAG Service
----------------------------
Coordinates chunk retrieval and LLM answer generation.

Flow:
  user question
    → retrieve relevant chunks (vector / BM25 / hybrid)
    → build context prompt from retrieved chunks
    → send to LLM
    → return answer + source citations

Important safety rule:
  If no relevant chunks are retrieved, the system returns a clear
  "not found" message instead of hallucinating an answer.
  answer_supported = False in the response signals this to the UI.
"""

import logging
import time
from pathlib import Path

from backend.app.core.config import get_settings
from backend.app.core.exceptions import LLMProviderError
from backend.app.extraction.llm_client import get_llm_client
from backend.app.rag.chunker import TextChunk, chunk_document_pages
from backend.app.rag.retriever import RAGRetriever, RetrievalMethod
from backend.app.schemas.rag import RAGChunk, RAGQueryResponse

logger = logging.getLogger(__name__)

# Singleton retriever — shared across requests
_retriever: RAGRetriever | None = None


def get_retriever() -> RAGRetriever:
    """Return the shared retriever instance."""
    global _retriever
    if _retriever is None:
        _retriever = RAGRetriever()
        _retriever.load_index()  # Try to load saved index
    return _retriever


RAG_SYSTEM_PROMPT = """You are a helpful assistant that answers questions based strictly on the provided document context.

RULES:
1. Only use information from the provided context to answer.
2. If the context does not contain enough information, say "I could not find this information in the available documents."
3. Always cite the source document and page when available.
4. Do not add information from your own knowledge.
5. Keep answers concise and factual.
"""

RAG_USER_PROMPT_TEMPLATE = """Answer the following question using only the information in the context below.

QUESTION: {question}

CONTEXT:
{context}

Provide a clear, direct answer. If the answer is not in the context, say so explicitly."""


class RAGService:
    """
    Handles document indexing and question answering.
    """

    def __init__(self):
        self._settings = get_settings()
        self._llm = get_llm_client()
        self._retriever = get_retriever()

    def index_document(
        self,
        document_id: str,
        source_filename: str,
        ocr_text: str,
        page_texts: list[str] | None = None,
    ) -> int:
        """
        Add a document to the RAG index.

        Args:
            document_id: Unique document ID.
            source_filename: Original filename.
            ocr_text: Full OCR text.
            page_texts: Per-page text (optional).

        Returns:
            Number of chunks created.
        """
        if page_texts:
            chunks = chunk_document_pages(
                page_texts=page_texts,
                document_id=document_id,
                source_filename=source_filename,
                chunk_size=self._settings.rag_chunk_size,
                chunk_overlap=self._settings.rag_chunk_overlap,
            )
        else:
            from backend.app.rag.chunker import chunk_text
            chunks = chunk_text(
                text=ocr_text,
                document_id=document_id,
                source_filename=source_filename,
                chunk_size=self._settings.rag_chunk_size,
                chunk_overlap=self._settings.rag_chunk_overlap,
            )

        if not chunks:
            logger.warning("No chunks created for document %s", document_id)
            return 0

        # Add new chunks to the retriever
        # For simplicity, rebuild the index with all chunks
        # In production, an incremental index would be more efficient
        existing_chunks = [
            c for c in self._retriever._chunks
            if c.document_id != document_id
        ]
        all_chunks = existing_chunks + chunks

        self._retriever.build_index(all_chunks)
        logger.info("Indexed document %s: %d chunks", document_id, len(chunks))
        return len(chunks)

    def query(
        self,
        question: str,
        document_ids: list[str] | None = None,
        top_k: int | None = None,
        retrieval_method: RetrievalMethod = "hybrid",
    ) -> RAGQueryResponse:
        """
        Answer a question using retrieved document context.

        Args:
            question: User's question.
            document_ids: Restrict search to specific documents.
            top_k: Number of chunks to retrieve.
            retrieval_method: vector, bm25, or hybrid.

        Returns:
            RAGQueryResponse with answer, sources, and metadata.
        """
        k = top_k or self._settings.rag_top_k

        # Retrieve relevant chunks
        retrieval_start = time.monotonic()
        try:
            retrieved = self._retriever.retrieve(
                query=question,
                top_k=k,
                method=retrieval_method,
                document_ids=document_ids,
            )
        except Exception as e:
            logger.warning("Retrieval failed or index not built: %s", e)
            # Return a graceful "not found" response instead of 500
            return RAGQueryResponse(
                question=question,
                answer="I could not find relevant information. No documents have been indexed yet. "
                       "Upload and extract documents first, then try again.",
                answer_supported=False,
                retrieval_method_used=retrieval_method,
                retrieval_time_seconds=0.0,
                warning=str(e),
            )
        retrieval_time = time.monotonic() - retrieval_start

        if not retrieved:
            return RAGQueryResponse(
                question=question,
                answer="I could not find relevant information in the available documents.",
                answer_supported=False,
                retrieval_method_used=retrieval_method,
                retrieval_time_seconds=retrieval_time,
                warning="No documents are indexed or no relevant chunks found.",
            )

        # Build context from retrieved chunks
        context_parts = []
        for i, (chunk, score, method) in enumerate(retrieved, start=1):
            context_parts.append(
                f"[Source {i}: {chunk.source_filename}, Page {chunk.page_number}]\n{chunk.text}"
            )
        context_str = "\n\n---\n\n".join(context_parts)

        # Generate answer
        user_prompt = RAG_USER_PROMPT_TEMPLATE.format(
            question=question,
            context=context_str,
        )

        generation_start = time.monotonic()
        try:
            llm_response = self._llm.chat(
                system_prompt=RAG_SYSTEM_PROMPT,
                user_prompt=user_prompt,
            )
            answer = llm_response.content.strip()
            input_tokens = llm_response.input_tokens
            output_tokens = llm_response.output_tokens
            model_used = llm_response.model
        except LLMProviderError as e:
            logger.error("LLM generation failed: %s", e)
            answer = "Answer generation failed due to an LLM error."
            input_tokens = output_tokens = 0
            model_used = None
        generation_time = time.monotonic() - generation_start

        # Build response chunks
        rag_chunks = [
            RAGChunk(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                source_filename=chunk.source_filename,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
                retrieval_score=round(score, 4),
                retrieval_method=method,
            )
            for chunk, score, method in retrieved
        ]

        # Detect "not found" answers
        not_found_phrases = ["could not find", "not found", "no information", "not in the context"]
        answer_supported = not any(phrase in answer.lower() for phrase in not_found_phrases)

        return RAGQueryResponse(
            question=question,
            answer=answer,
            retrieved_chunks=rag_chunks,
            answer_supported=answer_supported,
            retrieval_method_used=retrieval_method,
            retrieval_time_seconds=retrieval_time,
            generation_time_seconds=generation_time,
            model_used=model_used,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
