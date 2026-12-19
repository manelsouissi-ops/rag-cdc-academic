"""Read-only semantic retrieval over the Phase 3 explicit-vector collection."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

from .embeddings import DEFAULT_EMBEDDING_MODEL, EmbeddingError, OllamaEmbedder
from .vector_store import DEFAULT_COLLECTION_NAME, ChromaVectorStore, IndexProfile

DEFAULT_TOP_K = 4
DEFAULT_PERSIST_DIRECTORY = Path(__file__).resolve().parents[1] / "data" / "chroma_db"


class RetrievalError(RuntimeError):
    """Raised when a read-only retrieval request cannot be completed safely."""


class Embedder(Protocol):
    model: str

    def embed_query(self, text: str) -> list[float]: ...


class VectorStore(Protocol):
    def index_profile(self) -> IndexProfile: ...

    def query(self, query_vector: Sequence[float], top_k: int) -> list[dict[str, object]]: ...


@dataclass(frozen=True)
class RetrievedChunk:
    rank: int
    chunk_id: str
    document_id: str
    source_filename: str
    position: int
    sections: tuple[str, ...]
    page_start: int | None
    page_end: int | None
    text: str
    distance: float

    @property
    def score_interpretation(self) -> str:
        return "Chroma distance; lower values are closer."


class SemanticRetriever:
    """Reusable retrieval service that never writes to the index."""

    def __init__(self, store: VectorStore, embedder: Embedder) -> None:
        self.store = store
        self.embedder = embedder

    def retrieve(self, query: str, top_k: int = DEFAULT_TOP_K) -> list[RetrievedChunk]:
        if not isinstance(query, str) or not query.strip():
            raise RetrievalError("A nonempty retrieval question is required.")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise RetrievalError("top_k must be a positive integer.")
        try:
            profile = self.store.index_profile()
        except Exception as error:
            raise RetrievalError(f"Cannot inspect the ChromaDB collection: {error}") from error
        if profile.count == 0:
            raise RetrievalError("The ChromaDB collection is empty; index documents before retrieval.")
        if profile.embedding_model != self.embedder.model:
            raise RetrievalError(
                f"Embedding model mismatch: index uses {profile.embedding_model}, query uses {self.embedder.model}."
            )
        try:
            vector = self.embedder.embed_query(query.strip())
        except EmbeddingError as error:
            raise RetrievalError(f"Query embedding failed: {error}") from error
        if profile.embedding_dimension is None or len(vector) != profile.embedding_dimension:
            raise RetrievalError(
                f"Embedding dimension mismatch: index uses {profile.embedding_dimension}, query returned {len(vector)}."
            )
        try:
            rows = self.store.query(vector, min(top_k, profile.count))
        except Exception as error:
            raise RetrievalError(f"ChromaDB query failed: {error}") from error
        return [_to_retrieved_chunk(row, rank) for rank, row in enumerate(rows, start=1)]


def _to_retrieved_chunk(row: dict[str, object], rank: int) -> RetrievedChunk:
    metadata = row["metadata"]
    if not isinstance(metadata, dict):
        raise RetrievalError("ChromaDB returned invalid chunk metadata.")
    try:
        sections = tuple(json.loads(str(metadata["sections_json"])))
        page_start = json.loads(str(metadata["page_start_json"]))
        page_end = json.loads(str(metadata["page_end_json"]))
        return RetrievedChunk(
            rank=rank, chunk_id=str(row["id"]), document_id=str(metadata["document_id"]),
            source_filename=str(metadata["source_filename"]), position=int(metadata["position"]),
            sections=sections, page_start=page_start, page_end=page_end,
            text=str(row["document"]), distance=float(row["distance"]),
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise RetrievalError("ChromaDB returned incomplete chunk metadata.") from error


def retrieve(query: str, top_k: int = DEFAULT_TOP_K) -> list[RetrievedChunk]:
    """Retrieve top-k chunks from the existing Phase 3 collection without writing to it."""
    try:
        store = ChromaVectorStore(DEFAULT_PERSIST_DIRECTORY, DEFAULT_COLLECTION_NAME, create_if_missing=False)
    except Exception as error:
        raise RetrievalError(f"Cannot open the existing ChromaDB collection: {error}") from error
    return SemanticRetriever(store, OllamaEmbedder(model=DEFAULT_EMBEDDING_MODEL)).retrieve(query, top_k)
