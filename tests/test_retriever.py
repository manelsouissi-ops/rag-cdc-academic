import json

import pytest

from src.retriever import RetrievalError, SemanticRetriever
from src.vector_store import IndexProfile


class FakeEmbedder:
    def __init__(self, model="test-model", vector=None, error=None):
        self.model = model
        self.vector = vector or [0.1, 0.2, 0.3]
        self.error = error
        self.queries = []

    def embed_query(self, query):
        self.queries.append(query)
        if self.error:
            raise self.error
        return self.vector


class FakeStore:
    def __init__(self, profile=None, rows=None, query_error=None):
        self.profile = profile or IndexProfile("test", 1, "test-model", 3)
        self.rows = rows or []
        self.query_error = query_error
        self.queries = []

    def index_profile(self):
        return self.profile

    def query(self, vector, top_k):
        self.queries.append((vector, top_k))
        if self.query_error:
            raise self.query_error
        return self.rows[:top_k]


def row(chunk_id="chunk-1", distance=0.15):
    return {
        "id": chunk_id,
        "document": "Exigence hydraulique 12,5 m³/h.",
        "metadata": {
            "document_id": "doc-1", "source_filename": "fixture.md", "position": 2,
            "sections_json": json.dumps(["II. EXIGENCES"]),
            "page_start_json": "null", "page_end_json": "null",
        },
        "distance": distance,
    }


def test_retrieval_uses_query_embedding_and_preserves_metadata_in_order():
    store = FakeStore(
        profile=IndexProfile("test", 2, "test-model", 3),
        rows=[row("nearest", 0.1), row("next", 0.4)],
    )
    embedder = FakeEmbedder()
    hits = SemanticRetriever(store, embedder).retrieve("  question française  ", top_k=2)
    assert embedder.queries == ["question française"]
    assert store.queries == [([0.1, 0.2, 0.3], 2)]
    assert [hit.chunk_id for hit in hits] == ["nearest", "next"]
    assert hits[0].sections == ("II. EXIGENCES",)
    assert hits[0].page_start is None and hits[0].page_end is None
    assert "lower values" in hits[0].score_interpretation


@pytest.mark.parametrize("query,top_k", [("", 4), ("  ", 4), ("q", 0), ("q", -1), ("q", True), ("q", 1.5)])
def test_retrieval_rejects_empty_question_and_invalid_top_k(query, top_k):
    with pytest.raises(RetrievalError):
        SemanticRetriever(FakeStore(rows=[row()]), FakeEmbedder()).retrieve(query, top_k)


def test_retrieval_rejects_empty_collection_and_model_or_dimension_mismatch():
    with pytest.raises(RetrievalError, match="empty"):
        SemanticRetriever(FakeStore(profile=IndexProfile("test", 0, None, None)), FakeEmbedder()).retrieve("q")
    with pytest.raises(RetrievalError, match="model mismatch"):
        SemanticRetriever(FakeStore(), FakeEmbedder(model="other-model")).retrieve("q")
    with pytest.raises(RetrievalError, match="dimension mismatch"):
        SemanticRetriever(FakeStore(), FakeEmbedder(vector=[0.1, 0.2])).retrieve("q")


def test_retrieval_wraps_chromadb_failures_without_indexing_side_effects():
    store = FakeStore(rows=[row()], query_error=RuntimeError("database unavailable"))
    with pytest.raises(RetrievalError, match="ChromaDB query failed"):
        SemanticRetriever(store, FakeEmbedder()).retrieve("q")
    assert store.queries == [([0.1, 0.2, 0.3], 1)]
