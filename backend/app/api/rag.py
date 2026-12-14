"""RAG question-answering API routes."""

import logging
from fastapi import APIRouter, HTTPException, status
from backend.app.rag.rag_service import RAGService, get_retriever
from backend.app.schemas.rag import RAGQueryRequest, RAGQueryResponse, RAGIndexStatus

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["RAG"])


@router.post(
    "/rag/query",
    response_model=RAGQueryResponse,
    summary="Ask a question about indexed documents",
)
def rag_query(request: RAGQueryRequest):
    """
    Answer a question using the RAG (Retrieval-Augmented Generation) pipeline.

    Steps:
      1. Retrieve relevant document chunks.
      2. Build a context prompt.
      3. Generate an answer using the LLM.
      4. Return answer with source citations.

    If no relevant content is found, the response will indicate that the
    information could not be found — the system will not hallucinate.
    """
    service = RAGService()
    return service.query(
        question=request.question,
        document_ids=request.document_ids,
        top_k=request.top_k,
        retrieval_method=request.retrieval_method,
    )


@router.get(
    "/rag/status",
    response_model=RAGIndexStatus,
    summary="Get RAG index status",
)
def rag_status():
    """Return the current state of the RAG vector index."""
    retriever = get_retriever()
    stats = retriever.index_stats
    return RAGIndexStatus(
        is_built=stats["is_built"],
        document_count=stats["document_count"],
        chunk_count=stats["chunk_count"],
        embedding_model=stats["embedding_model"],
        vector_store=stats["vector_store"],
        index_path=stats["index_path"],
    )
