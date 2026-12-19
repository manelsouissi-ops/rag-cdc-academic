"""Generate local Ollama embeddings and persist explicit vectors in ChromaDB."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.chunker import chunk_documents
from src.corpus import load_active_document_paths
from src.document_loader import DocumentLoadError, load_document
from src.embeddings import DEFAULT_EMBEDDING_MODEL, EmbeddingError, OllamaEmbedder
from src.preprocessing import preprocess_documents
from src.vector_store import DEFAULT_COLLECTION_NAME, ChromaVectorStore

PERSIST_DIRECTORY = ROOT / "data" / "chroma_db"
EVIDENCE_DIRECTORY = ROOT / "evidence" / "phase3_indexing"


def main() -> int:
    errors: list[str] = []
    records = []
    for path in load_active_document_paths(ROOT):
        try:
            records.extend(load_document(path))
        except DocumentLoadError as error:
            errors.append(str(error))
    if errors:
        print(json.dumps({"status": "failed", "errors": errors}, ensure_ascii=False, indent=2))
        return 1

    chunks = chunk_documents(preprocess_documents(records), target_tokens=600, overlap_tokens=50)
    store = ChromaVectorStore(PERSIST_DIRECTORY, DEFAULT_COLLECTION_NAME)
    plan = store.plan_index(chunks, DEFAULT_EMBEDDING_MODEL)
    dimension: int | None = None
    try:
        if plan.chunks_to_embed:
            batch = OllamaEmbedder(model=DEFAULT_EMBEDDING_MODEL).embed_texts(
                [chunk.text for chunk in plan.chunks_to_embed]
            )
            dimension = batch.dimension
            result = store.sync(chunks, batch.vectors, batch.model, plan)
        else:
            result = store.sync(chunks, [], DEFAULT_EMBEDDING_MODEL, plan)
            existing = store.get_chunk_metadata(chunks[0].chunk_id) if chunks else None
            dimension = None if existing is None else int(existing.get("embedding_dimension", 0)) or None
    except (EmbeddingError, ValueError) as error:
        print(json.dumps({"status": "failed", "errors": [str(error)]}, ensure_ascii=False, indent=2))
        return 1

    verified = result.stored_count == len(chunks)
    metadata = store.get_chunk_metadata(chunks[0].chunk_id) if chunks else None
    report = {
        "status": "success" if verified else "failed_verification",
        "embedding_model": DEFAULT_EMBEDDING_MODEL,
        "embedding_dimension": dimension,
        "collection_name": DEFAULT_COLLECTION_NAME,
        "chunks": len(chunks),
        "vectors_stored": result.stored_count,
        "vectors_upserted": result.upserted_count,
        "vectors_unchanged": result.unchanged_count,
        "stale_vectors_deleted": result.deleted_count,
        "metadata_verified": bool(metadata and metadata.get("embedding_model") == DEFAULT_EMBEDDING_MODEL),
        "errors": errors,
    }
    EVIDENCE_DIRECTORY.mkdir(parents=True, exist_ok=True)
    (EVIDENCE_DIRECTORY / "indexing_results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if verified else 1


if __name__ == "__main__":
    raise SystemExit(main())
