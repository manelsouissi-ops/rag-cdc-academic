import json

from src.models import Chunk
from src.vector_store import ChromaVectorStore


def make_chunk(chunk_id: str, text: str, document_id: str = "doc", section: tuple[str, ...] = ("I. TEST",)) -> Chunk:
    return Chunk(
        chunk_id=chunk_id, document_id=document_id, source_filename=f"{document_id}.md",
        text=text, position=0, section=section, page_start=None, page_end=None,
        token_count=len(text.split()), source_type="markdown",
    )


def test_chroma_insertion_metadata_and_idempotency(tmp_path):
    store = ChromaVectorStore(tmp_path / "chroma", "phase3_test_one")
    chunk = make_chunk("doc-chunk-1", "Exigence 12,5 m³/h")
    plan = store.plan_index([chunk], "test-model")
    result = store.sync([chunk], [[0.1, 0.2, 0.3]], "test-model", plan)
    assert (result.upserted_count, result.stored_count) == (1, 1)
    metadata = store.get_chunk_metadata(chunk.chunk_id)
    assert metadata["source_filename"] == "doc.md"
    assert json.loads(metadata["sections_json"]) == ["I. TEST"]
    assert json.loads(metadata["page_start_json"]) is None
    assert metadata["embedding_dimension"] == 3

    second_plan = store.plan_index([chunk], "test-model")
    second = store.sync([chunk], [], "test-model", second_plan)
    assert (second.upserted_count, second.unchanged_count, second.stored_count) == (0, 1, 1)


def test_changed_chunk_replaces_stale_record(tmp_path):
    store = ChromaVectorStore(tmp_path / "chroma", "phase3_test_update")
    original = make_chunk("doc-old", "Première exigence")
    store.sync([original], [[0.1, 0.2]], "test-model")
    changed = make_chunk("doc-new", "Exigence corrigée")
    plan = store.plan_index([changed], "test-model")
    result = store.sync([changed], [[0.3, 0.4]], "test-model", plan)
    assert (result.deleted_count, result.upserted_count, result.stored_count) == (1, 1, 1)
    assert store.get_chunk_metadata("doc-old") is None
    assert store.get_chunk_metadata("doc-new") is not None


def test_collections_are_isolated(tmp_path):
    first = ChromaVectorStore(tmp_path / "chroma", "phase3_test_alpha")
    second = ChromaVectorStore(tmp_path / "chroma", "phase3_test_beta")
    first.sync([make_chunk("alpha-1", "alpha")], [[0.1, 0.2]], "test-model")
    assert first.collection.count() == 1
    assert second.collection.count() == 0


def test_manifest_style_sync_removes_document_no_longer_in_active_set(tmp_path):
    store = ChromaVectorStore(tmp_path / "chroma", "phase3_test_stale_document")
    active = make_chunk("active-1", "active", document_id="active")
    removed = make_chunk("removed-1", "removed", document_id="removed")
    store.sync([active, removed], [[0.1, 0.2], [0.3, 0.4]], "test-model")
    plan = store.plan_index([active], "test-model")
    result = store.sync([active], [], "test-model", plan)
    assert (result.deleted_count, result.stored_count) == (1, 1)
