"""
Knowledge Base Module.
Builds a FAISS vector index from document chunks using local sentence-transformers.
Provides semantic search for FAQ retrieval.
"""

import logging
from typing import Optional

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

from config import (
    EMBEDDING_MODEL,
    EMBEDDING_DIMENSION,
    TOP_K_RESULTS,
    SIMILARITY_THRESHOLD,
)
from modules.pdf_parser import DocumentChunk

logger = logging.getLogger(__name__)


class KnowledgeBase:
    """
    Vector-based knowledge store using FAISS and local sentence-transformers.
    Embeds FAQ document chunks and provides semantic similarity search.
    No external API needed for embeddings.
    """

    def __init__(self):
        self.index: Optional[faiss.IndexFlatIP] = None
        self.chunks: list[DocumentChunk] = []
        self._initialized = False
        self._model: Optional[SentenceTransformer] = None

    @property
    def model(self) -> SentenceTransformer:
        """Lazy-load the sentence-transformer model."""
        if self._model is None:
            logger.info(f"Loading embedding model: {EMBEDDING_MODEL}...")
            self._model = SentenceTransformer(EMBEDDING_MODEL)
            logger.info("Embedding model loaded.")
        return self._model

    def _embed_texts(self, texts: list[str]) -> np.ndarray:
        """
        Generate embeddings for a list of texts using sentence-transformers.

        Args:
            texts: List of text strings to embed.

        Returns:
            Numpy array of shape (len(texts), EMBEDDING_DIMENSION).
        """
        embeddings = self.model.encode(
            texts,
            show_progress_bar=False,
            normalize_embeddings=True,  # Pre-normalize for cosine similarity
        )
        return np.array(embeddings, dtype=np.float32)

    def _embed_query(self, query: str) -> np.ndarray:
        """Embed a single query for retrieval."""
        embedding = self.model.encode(
            [query],
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return np.array(embedding, dtype=np.float32)

    def build_index(self, chunks: list[DocumentChunk]) -> None:
        """
        Build the FAISS index from document chunks.

        Args:
            chunks: List of DocumentChunk objects from the PDF parser.
        """
        if not chunks:
            logger.warning("No chunks provided to build index.")
            return

        self.chunks = chunks
        texts = [chunk.text for chunk in chunks]

        logger.info(f"Embedding {len(texts)} chunks...")
        embeddings = self._embed_texts(texts)

        # Build FAISS index (Inner Product on normalized vectors = cosine similarity)
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)
        self._initialized = True

        logger.info(
            f"FAISS index built with {self.index.ntotal} vectors "
            f"(dim={dim})."
        )

    def search(self, query: str, top_k: int = TOP_K_RESULTS) -> list[dict]:
        """
        Search the knowledge base for chunks most similar to the query.

        Args:
            query: The customer's question.
            top_k: Number of top results to return.

        Returns:
            List of dicts with 'chunk', 'score', and 'is_relevant' keys.
        """
        if not self._initialized or self.index is None:
            logger.error("Knowledge base not initialized. Call build_index() first.")
            return []

        query_vector = self._embed_query(query)
        scores, indices = self.index.search(query_vector, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append(
                {
                    "chunk": self.chunks[idx],
                    "score": float(score),
                    "is_relevant": float(score) >= SIMILARITY_THRESHOLD,
                }
            )

        return results

    def get_relevant_context(
        self, query: str, top_k: int = TOP_K_RESULTS
    ) -> tuple[str, bool]:
        """
        Retrieve relevant FAQ context for a query.

        Args:
            query: The customer's question.
            top_k: Number of chunks to retrieve.

        Returns:
            Tuple of (context_string, has_relevant_results).
        """
        results = self.search(query, top_k)

        if not results:
            return "", False

        # Check if any result is above the relevance threshold
        has_relevant = any(r["is_relevant"] for r in results)

        # Build context from top results
        context_parts = []
        for r in results:
            chunk = r["chunk"]
            context_parts.append(f"[Score: {r['score']:.3f}] {chunk.text}")

        context = "\n\n---\n\n".join(context_parts)
        return context, has_relevant

    @property
    def is_ready(self) -> bool:
        """Check if the knowledge base is initialized and ready for queries."""
        return self._initialized
