"""
DocuMind AI — RAG Retriever
------------------------------
Implements vector search, BM25 keyword search, and hybrid retrieval.

Why hybrid retrieval?
  Vector search finds semantically similar content (good for paraphrased queries).
  BM25 finds exact keyword matches (good for specific terms like "MEM-10021").
  Hybrid search combines both — it recovers information that either method alone misses.

Architecture:
  1. FAISS stores embeddings and supports fast approximate nearest-neighbour search.
  2. BM25 (from rank_bm25) scores documents by term frequency and inverse document frequency.
  3. Hybrid combines normalised scores from both methods.
  4. Sentence Transformers generate the query and document embeddings.
"""

import json
import logging
import pickle
from pathlib import Path
from typing import Literal

import numpy as np

from backend.app.core.config import get_settings
from backend.app.core.exceptions import IndexNotBuiltError
from backend.app.rag.chunker import TextChunk

logger = logging.getLogger(__name__)

RetrievalMethod = Literal["vector", "bm25", "hybrid"]


class RAGRetriever:
    """
    Vector + BM25 + hybrid retriever backed by FAISS.

    Usage:
        retriever = RAGRetriever()
        retriever.build_index(chunks)
        results = retriever.retrieve("What is the diagnosis code?", top_k=5)
    """

    def __init__(self):
        self._settings = get_settings()
        self._chunks: list[TextChunk] = []
        self._embeddings: np.ndarray | None = None
        self._faiss_index = None
        self._bm25 = None
        self._embedding_model = None
        self._is_built = False
        self._index_path = Path(self._settings.rag_index_path)

    def _get_embedding_model(self):
        """Lazily load the sentence transformer model."""
        if self._embedding_model is None:
            try:
                from sentence_transformers import SentenceTransformer
                # Use local_files_only=True if no internet, falls back gracefully
                try:
                    self._embedding_model = SentenceTransformer(
                        self._settings.embedding_model,
                        local_files_only=False,
                    )
                except Exception:
                    # If model download fails, raise a clear error
                    raise ImportError(
                        f"Could not load embedding model '{self._settings.embedding_model}'. "
                        "Ensure internet access or pre-download the model."
                    )
                logger.info("Loaded embedding model: %s", self._settings.embedding_model)
            except ImportError:
                raise ImportError(
                    "sentence-transformers is not installed. "
                    "Run: pip install sentence-transformers"
                )
        return self._embedding_model

    def build_index(self, chunks: list[TextChunk]) -> None:
        """
        Build FAISS and BM25 indices from a list of chunks.

        Steps:
          1. Generate embeddings for all chunk texts.
          2. Build a FAISS IndexFlatIP (inner product = cosine similarity for normalised vectors).
          3. Build a BM25Okapi index on tokenised chunk texts.
          4. Save both indices to disk for persistence.
        """
        if not chunks:
            raise ValueError("Cannot build index from empty chunk list")

        self._chunks = chunks
        logger.info("Building RAG index from %d chunks...", len(chunks))

        # Generate embeddings
        model = self._get_embedding_model()
        texts = [c.text for c in chunks]
        embeddings = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        self._embeddings = np.array(embeddings, dtype=np.float32)

        # Build FAISS index
        try:
            import faiss
            dimension = self._embeddings.shape[1]
            self._faiss_index = faiss.IndexFlatIP(dimension)
            self._faiss_index.add(self._embeddings)
            logger.info("FAISS index built: dimension=%d chunks=%d", dimension, len(chunks))
        except ImportError:
            logger.warning("faiss-cpu not installed. Vector search will be unavailable.")
            self._faiss_index = None

        # Build BM25 index
        try:
            from rank_bm25 import BM25Okapi
            tokenised = [text.lower().split() for text in texts]
            self._bm25 = BM25Okapi(tokenised)
            logger.info("BM25 index built")
        except ImportError:
            logger.warning("rank_bm25 not installed. BM25 search will be unavailable.")
            self._bm25 = None

        self._is_built = True
        self._save_index()

    def _save_index(self) -> None:
        """Persist the index to disk."""
        self._index_path.mkdir(parents=True, exist_ok=True)
        # Save chunks metadata
        chunks_data = [
            {
                "chunk_id": c.chunk_id,
                "document_id": c.document_id,
                "source_filename": c.source_filename,
                "page_number": c.page_number,
                "chunk_index": c.chunk_index,
                "text": c.text,
            }
            for c in self._chunks
        ]
        with open(self._index_path / "chunks.json", "w", encoding="utf-8") as f:
            json.dump(chunks_data, f, indent=2)

        # Save embeddings
        if self._embeddings is not None:
            np.save(str(self._index_path / "embeddings.npy"), self._embeddings)

        # Save FAISS index
        if self._faiss_index is not None:
            try:
                import faiss
                faiss.write_index(self._faiss_index, str(self._index_path / "faiss.index"))
            except Exception as e:
                logger.warning("Could not save FAISS index: %s", e)

        # Save BM25
        if self._bm25 is not None:
            with open(self._index_path / "bm25.pkl", "wb") as f:
                pickle.dump(self._bm25, f)

        logger.info("RAG index saved to %s", self._index_path)

    def load_index(self) -> bool:
        """Load a previously saved index from disk. Returns True if successful."""
        chunks_path = self._index_path / "chunks.json"
        if not chunks_path.exists():
            return False

        try:
            with open(chunks_path, encoding="utf-8") as f:
                chunks_data = json.load(f)
            self._chunks = [
                TextChunk(
                    chunk_id=c["chunk_id"],
                    document_id=c["document_id"],
                    source_filename=c["source_filename"],
                    page_number=c["page_number"],
                    chunk_index=c["chunk_index"],
                    text=c["text"],
                    start_char=0,
                    end_char=len(c["text"]),
                )
                for c in chunks_data
            ]

            embeddings_path = self._index_path / "embeddings.npy"
            if embeddings_path.exists():
                self._embeddings = np.load(str(embeddings_path))

            faiss_path = self._index_path / "faiss.index"
            if faiss_path.exists():
                try:
                    import faiss
                    self._faiss_index = faiss.read_index(str(faiss_path))
                except Exception:
                    pass

            bm25_path = self._index_path / "bm25.pkl"
            if bm25_path.exists():
                with open(bm25_path, "rb") as f:
                    self._bm25 = pickle.load(f)

            self._is_built = True
            logger.info("Loaded RAG index: %d chunks", len(self._chunks))
            return True
        except Exception as e:
            logger.error("Failed to load RAG index: %s", e)
            return False

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        method: RetrievalMethod = "hybrid",
        document_ids: list[str] | None = None,
    ) -> list[tuple[TextChunk, float, str]]:
        """
        Retrieve the most relevant chunks for a query.

        Args:
            query: User question.
            top_k: Number of results to return.
            method: "vector", "bm25", or "hybrid".
            document_ids: Restrict to specific document IDs.

        Returns:
            List of (chunk, score, method) tuples, sorted by score descending.
        """
        if not self._is_built:
            if not self.load_index():
                raise IndexNotBuiltError(
                    "RAG index not built. Call build_index() first or upload and index documents."
                )

        k = top_k or self._settings.rag_top_k

        # Filter chunks by document if requested
        if document_ids:
            indices = [i for i, c in enumerate(self._chunks) if c.document_id in document_ids]
        else:
            indices = list(range(len(self._chunks)))

        if not indices:
            return []

        if method == "vector":
            return self._vector_search(query, k, indices)
        elif method == "bm25":
            return self._bm25_search(query, k, indices)
        else:
            return self._hybrid_search(query, k, indices)

    def _vector_search(
        self, query: str, top_k: int, indices: list[int]
    ) -> list[tuple[TextChunk, float, str]]:
        """FAISS-based cosine similarity search."""
        if self._faiss_index is None or self._embeddings is None:
            logger.warning("FAISS index not available, falling back to BM25")
            return self._bm25_search(query, top_k, indices)

        model = self._get_embedding_model()
        query_embedding = model.encode([query], normalize_embeddings=True)
        query_vec = np.array(query_embedding, dtype=np.float32)

        # Search the full index then filter
        k_search = min(top_k * 3, len(self._chunks))
        scores, faiss_indices = self._faiss_index.search(query_vec, k_search)

        results = []
        seen = set()
        for score, idx in zip(scores[0], faiss_indices[0]):
            if idx < 0 or idx not in indices or idx in seen:
                continue
            seen.add(idx)
            results.append((self._chunks[idx], float(score), "vector"))
            if len(results) >= top_k:
                break

        return results

    def _bm25_search(
        self, query: str, top_k: int, indices: list[int]
    ) -> list[tuple[TextChunk, float, str]]:
        """BM25 keyword search."""
        if self._bm25 is None:
            return []

        query_tokens = query.lower().split()
        # Get scores for all chunks, then filter
        all_scores = self._bm25.get_scores(query_tokens)

        filtered = [(i, all_scores[i]) for i in indices]
        filtered.sort(key=lambda x: x[1], reverse=True)

        results = []
        for idx, score in filtered[:top_k]:
            if score > 0:
                results.append((self._chunks[idx], float(score), "bm25"))

        return results

    def _hybrid_search(
        self, query: str, top_k: int, indices: list[int]
    ) -> list[tuple[TextChunk, float, str]]:
        """
        Combine vector and BM25 scores using reciprocal rank fusion (RRF).

        RRF score = sum(1 / (rank + k)) across both rankings.
        k=60 is a standard constant that reduces the influence of very high ranks.

        Why RRF instead of simple score averaging?
          BM25 scores are not on the same scale as cosine similarities.
          RRF normalises by rank position rather than raw score.
        """
        K_CONSTANT = 60

        vector_results = self._vector_search(query, top_k * 2, indices)
        bm25_results = self._bm25_search(query, top_k * 2, indices)

        rrf_scores: dict[str, float] = {}
        chunk_map: dict[str, TextChunk] = {}

        for rank, (chunk, _, _) in enumerate(vector_results):
            rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0) + 1 / (rank + 1 + K_CONSTANT)
            chunk_map[chunk.chunk_id] = chunk

        for rank, (chunk, _, _) in enumerate(bm25_results):
            rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0) + 1 / (rank + 1 + K_CONSTANT)
            chunk_map[chunk.chunk_id] = chunk

        sorted_chunks = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

        return [
            (chunk_map[chunk_id], score, "hybrid")
            for chunk_id, score in sorted_chunks[:top_k]
        ]

    @property
    def index_stats(self) -> dict:
        return {
            "is_built": self._is_built,
            "document_count": len({c.document_id for c in self._chunks}),
            "chunk_count": len(self._chunks),
            "embedding_model": self._settings.embedding_model,
            "vector_store": "faiss" if self._faiss_index is not None else "none",
            "index_path": str(self._index_path),
        }
