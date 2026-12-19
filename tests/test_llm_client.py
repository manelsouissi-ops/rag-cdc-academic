import pytest
import requests

from src.llm_client import LLMError, OllamaLLM


class FakeResponse:
    def __init__(self, payload=None, error=None):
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
        self.payload = None

    def post(self, url, json, timeout):
        self.payload = (url, json, timeout)
        if self.error:
            raise self.error
        return self.response


def test_llm_client_uses_local_model_low_temperature_and_parses_answer():
    session = FakeSession(FakeResponse({"response": "Réponse [S1]"}))
    client = OllamaLLM(session=session, temperature=0.1)
    assert client.generate("Question", "Système") == "Réponse [S1]"
    assert session.payload[1]["model"] == "qwen3:1.7b"
    assert session.payload[1]["options"]["temperature"] == 0.1
    assert session.payload[1]["stream"] is False


def test_llm_client_rejects_connection_failure_and_empty_response():
    with pytest.raises(LLMError, match="Cannot reach Ollama"):
        OllamaLLM(session=FakeSession(error=requests.ConnectionError("offline"))).generate("Q", "S")
    with pytest.raises(LLMError, match="empty"):
        OllamaLLM(session=FakeSession(FakeResponse({"response": "  "}))).generate("Q", "S")
