"""
DocuMind AI — RAG Schemas
----------------------------
Request/response shapes for the RAG question-answering endpoint.
"""

from pydantic import BaseModel, Field


class RAGChunk(BaseModel):
    """A single retrieved document chunk with its source reference."""
    chunk_id: str
    document_id: str | None = None
    source_filename: str | None = None
    page_number: int | None = None
    chunk_index: int | None = None
    text: str
    retrieval_score: float | None = None
    retrieval_method: str | None = None  # vector, bm25, hybrid


class RAGQueryRequest(BaseModel):
    """Incoming question for the RAG system."""
    question: str = Field(..., min_length=3, max_length=1000)
    document_ids: list[str] | None = Field(
        None,
        description="Restrict retrieval to specific document IDs. None = search all."
    )
    top_k: int = Field(5, ge=1, le=20)
    retrieval_method: str = Field(
        "hybrid",
        description="Options: vector, bm25, hybrid"
    )
    include_sources: bool = True


class RAGQueryResponse(BaseModel):
    """Answer returned by the RAG system."""
    question: str
    answer: str
    retrieved_chunks: list[RAGChunk] = Field(default_factory=list)
    answer_supported: bool = Field(
        ...,
        description="True if the answer is grounded in retrieved chunks. False if no relevant context found."
    )
    retrieval_method_used: str | None = None
    retrieval_time_seconds: float | None = None
    generation_time_seconds: float | None = None
    model_used: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    warning: str | None = Field(
        None,
        description="Set when answer confidence is low or no relevant context was retrieved."
    )


class RAGIndexStatus(BaseModel):
    """Status of the RAG vector index."""
    is_built: bool
    document_count: int
    chunk_count: int
    embedding_model: str | None = None
    vector_store: str | None = None
    index_path: str | None = None
    last_updated: str | None = None
