import math

import pytest
import requests

from src.embeddings import EmbeddingError, OllamaEmbedder, parse_embedding_response, validate_vectors


class FakeResponse:
    def __init__(self, payload, error=None):
        self.payload = payload
        self.error = error

    def raise_for_status(self):
        if self.error:
            raise self.error

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    def post(self, url, json, timeout):
        self.calls.append((url, json, timeout))
        if self.error:
            raise self.error
        return self.response


def test_embedding_response_parsing_and_model_request():
    session = FakeSession(FakeResponse({"embeddings": [[0.1, 0.2], [0.3, 0.4]]}))
    batch = OllamaEmbedder(model="nomic-embed-text:latest", session=session).embed_texts(["un", "deux"])
    assert batch.dimension == 2
    assert batch.vectors == [[0.1, 0.2], [0.3, 0.4]]
    assert session.calls[0][1] == {"model": "nomic-embed-text:latest", "input": ["un", "deux"]}


@pytest.mark.parametrize("vectors", [[], [[]], [[1.0], [2.0, 3.0]], [[math.nan]]])
def test_vector_validation_rejects_invalid_dimensions_and_values(vectors):
    with pytest.raises(EmbeddingError):
        validate_vectors(vectors)


def test_embedding_rejects_empty_text_and_api_failure():
    with pytest.raises(EmbeddingError, match="empty text"):
        OllamaEmbedder(session=FakeSession()).embed_texts(["  "])
    session = FakeSession(error=requests.ConnectionError("offline"))
    with pytest.raises(EmbeddingError, match="Cannot reach Ollama"):
        OllamaEmbedder(session=session).embed_texts(["texte"])


def test_embedding_response_requires_matching_vector_count():
    with pytest.raises(EmbeddingError, match="returned 1 vectors"):
        parse_embedding_response({"embeddings": [[0.1, 0.2]]}, expected_count=2)
