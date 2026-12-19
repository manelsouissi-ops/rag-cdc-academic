"""Explicit local embeddings through the Ollama REST API."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from typing import Any, Sequence

import requests

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_EMBEDDING_MODEL = "nomic-embed-text:latest"


class EmbeddingError(RuntimeError):
    """Raised when an Ollama embedding cannot be safely used."""


@dataclass(frozen=True)
class EmbeddingBatch:
    model: str
    vectors: list[list[float]]
    dimension: int


def validate_vectors(vectors: Sequence[Sequence[object]], expected_count: int | None = None) -> list[list[float]]:
    """Reject empty, non-finite, and inconsistent vectors before indexing."""
    if expected_count is not None and len(vectors) != expected_count:
        raise EmbeddingError(f"Ollama returned {len(vectors)} vectors for {expected_count} inputs.")
    if not vectors:
        raise EmbeddingError("Ollama returned no embedding vectors.")
    dimension = len(vectors[0])
    if dimension == 0:
        raise EmbeddingError("Ollama returned an empty embedding vector.")
    validated: list[list[float]] = []
    for index, vector in enumerate(vectors):
        if len(vector) != dimension:
            raise EmbeddingError(f"Embedding {index} has dimension {len(vector)}, expected {dimension}.")
        clean_vector: list[float] = []
        for value in vector:
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
                raise EmbeddingError(f"Embedding {index} contains a non-finite or non-numeric value.")
            clean_vector.append(float(value))
        validated.append(clean_vector)
    return validated


def parse_embedding_response(payload: object, expected_count: int) -> list[list[float]]:
    """Parse Ollama's current `/api/embed` response without accepting malformed data."""
    if not isinstance(payload, dict):
        raise EmbeddingError("Ollama returned an invalid embedding response.")
    vectors = payload.get("embeddings")
    if not isinstance(vectors, list) or any(not isinstance(vector, list) for vector in vectors):
        raise EmbeddingError("Ollama response does not contain an embeddings list.")
    return validate_vectors(vectors, expected_count)


class OllamaEmbedder:
    """CPU-compatible client that uses the same model for documents and queries."""

    def __init__(self, model: str = DEFAULT_EMBEDDING_MODEL, base_url: str = DEFAULT_OLLAMA_URL,
                 timeout_seconds: float = 120.0, session: requests.Session | Any | None = None) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.session = session or requests.Session()

    def embed_texts(self, texts: Sequence[str]) -> EmbeddingBatch:
        """Embed nonempty text inputs with Ollama; source text is never logged."""
        if not texts:
            raise EmbeddingError("No texts were supplied for embedding.")
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise EmbeddingError("Cannot embed empty text.")
        try:
            response = self.session.post(
                f"{self.base_url}/api/embed",
                json={"model": self.model, "input": list(texts)},
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            vectors = parse_embedding_response(response.json(), len(texts))
        except requests.RequestException as error:
            raise EmbeddingError(
                f"Cannot reach Ollama at {self.base_url}. Confirm Ollama is running and {self.model} is installed."
            ) from error
        except ValueError as error:
            raise EmbeddingError("Ollama returned invalid JSON for an embedding request.") from error
        return EmbeddingBatch(model=self.model, vectors=vectors, dimension=len(vectors[0]))

    def embed_query(self, text: str) -> list[float]:
        """Future retrieval queries use exactly the configured document model."""
        return self.embed_texts([text]).vectors[0]
