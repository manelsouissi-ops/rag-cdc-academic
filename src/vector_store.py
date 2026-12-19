"""Persistent ChromaDB storage for explicit Ollama vectors only."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import chromadb

from .models import Chunk

DEFAULT_COLLECTION_NAME = "university_rag_cdc_phase3"


@dataclass(frozen=True)
class IndexPlan:
    chunks_to_embed: list[Chunk]
    unchanged_count: int
    stale_ids: list[str]


@dataclass(frozen=True)
class IndexingResult:
    upserted_count: int
    unchanged_count: int
    deleted_count: int
    stored_count: int


@dataclass(frozen=True)
class IndexProfile:
    collection_name: str
    count: int
    embedding_model: str | None
    embedding_dimension: int | None


def chunk_source_hash(chunk: Chunk) -> str:
    """Hash all source fields that should trigger a record and vector refresh."""
    payload = json.dumps(chunk.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def chunk_metadata(chunk: Chunk, embedding_model: str) -> dict[str, str | int | float | bool]:
    """Use only Chroma-compatible scalar metadata; JSON encodes lists and nulls."""
    return {
        "chunk_id": chunk.chunk_id,
        "document_id": chunk.document_id,
        "source_filename": chunk.source_filename,
        "position": chunk.position,
        "token_count": chunk.token_count,
        "source_type": chunk.source_type,
        "sections_json": json.dumps(list(chunk.section), ensure_ascii=False),
        "page_start_json": json.dumps(chunk.page_start),
        "page_end_json": json.dumps(chunk.page_end),
        "embedding_model": embedding_model,
        "embedding_dimension": 0,
        "source_hash": chunk_source_hash(chunk),
    }


class ChromaVectorStore:
    """Small explicit-vector store, isolated in a caller-selected local directory."""

    def __init__(self, persist_directory: str | Path, collection_name: str = DEFAULT_COLLECTION_NAME,
                 create_if_missing: bool = True) -> None:
        self.persist_directory = Path(persist_directory)
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(path=str(self.persist_directory))
        if create_if_missing:
            self.collection = self.client.get_or_create_collection(
                name=collection_name, embedding_function=None,
                metadata={"purpose": "university_rag_phase3", "embedding_provider": "ollama"},
            )
        else:
            self.collection = self.client.get_collection(name=collection_name, embedding_function=None)

    def index_profile(self) -> IndexProfile:
        """Read index compatibility metadata without embedding, upserting, or deleting."""
        count = self.collection.count()
        if count == 0:
            return IndexProfile(self.collection_name, 0, None, None)
        records = self.collection.get(include=["metadatas"])
        models = {metadata.get("embedding_model") for metadata in records["metadatas"]}
        dimensions = {metadata.get("embedding_dimension") for metadata in records["metadatas"]}
        if len(models) != 1 or None in models or len(dimensions) != 1 or None in dimensions:
            raise ValueError("The collection has inconsistent embedding metadata.")
        return IndexProfile(self.collection_name, count, str(models.pop()), int(dimensions.pop()))

    def source_document_count(self) -> int:
        """Return the number of indexed source documents without querying vectors."""
        records = self.collection.get(include=["metadatas"])
        return len({metadata.get("document_id") for metadata in records["metadatas"]})

    def query(self, query_vector: Sequence[float], top_k: int) -> list[dict[str, object]]:
        """Search explicit vectors and return rows sorted by Chroma distance (lower is closer)."""
        result = self.collection.query(
            query_embeddings=[list(query_vector)], n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        ids, documents, metadatas, distances = (
            result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
        )
        return [
            {"id": chunk_id, "document": document, "metadata": metadata, "distance": distance}
            for chunk_id, document, metadata, distance in zip(ids, documents, metadatas, distances)
        ]

    def plan_index(self, chunks: Iterable[Chunk], embedding_model: str) -> IndexPlan:
        chunks = list(chunks)
        by_document: dict[str, list[Chunk]] = defaultdict(list)
        for chunk in chunks:
            by_document[chunk.document_id].append(chunk)
        existing_by_id: dict[str, dict[str, object]] = {}
        stale_ids: list[str] = []
        for document_id, document_chunks in by_document.items():
            stored = self.collection.get(where={"document_id": document_id}, include=["metadatas"])
            stored_ids = set(stored["ids"])
            current_ids = {chunk.chunk_id for chunk in document_chunks}
            stale_ids.extend(sorted(stored_ids - current_ids))
            existing_by_id.update(zip(stored["ids"], stored["metadatas"]))
        # The manifest is the complete active corpus, so remove records from
        # documents that were previously indexed but are no longer selected.
        active_document_ids = set(by_document)
        all_stored = self.collection.get(include=["metadatas"])
        stale_ids.extend(
            chunk_id for chunk_id, metadata in zip(all_stored["ids"], all_stored["metadatas"])
            if metadata.get("document_id") not in active_document_ids
        )
        to_embed = [
            chunk for chunk in chunks
            if (existing := existing_by_id.get(chunk.chunk_id)) is None
            or existing.get("source_hash") != chunk_source_hash(chunk)
            or existing.get("embedding_model") != embedding_model
        ]
        return IndexPlan(chunks_to_embed=to_embed, unchanged_count=len(chunks) - len(to_embed), stale_ids=sorted(set(stale_ids)))

    def sync(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]], embedding_model: str,
             plan: IndexPlan | None = None) -> IndexingResult:
        """Delete stale document records and upsert changed/new chunks with caller vectors."""
        plan = plan or self.plan_index(chunks, embedding_model)
        if len(vectors) != len(plan.chunks_to_embed):
            raise ValueError("The number of vectors must match the chunks selected for embedding.")
        if plan.stale_ids:
            self.collection.delete(ids=plan.stale_ids)
        if plan.chunks_to_embed:
            dimension = len(vectors[0])
            if dimension == 0 or any(len(vector) != dimension for vector in vectors):
                raise ValueError("Vectors must be nonempty and have one shared dimension.")
            metadata = [chunk_metadata(chunk, embedding_model) for chunk in plan.chunks_to_embed]
            for item in metadata:
                item["embedding_dimension"] = dimension
            self.collection.upsert(
                ids=[chunk.chunk_id for chunk in plan.chunks_to_embed],
                embeddings=[list(vector) for vector in vectors],
                documents=[chunk.text for chunk in plan.chunks_to_embed],
                metadatas=metadata,
            )
        return IndexingResult(
            upserted_count=len(plan.chunks_to_embed), unchanged_count=plan.unchanged_count,
            deleted_count=len(plan.stale_ids), stored_count=self.collection.count(),
        )

    def get_chunk_metadata(self, chunk_id: str) -> dict[str, object] | None:
        """Read metadata for verification without running semantic retrieval."""
        result = self.collection.get(ids=[chunk_id], include=["metadatas"])
        return result["metadatas"][0] if result["ids"] else None
