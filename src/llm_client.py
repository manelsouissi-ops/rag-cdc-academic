"""Local, deterministic-ish answer generation through the Ollama REST API."""

from __future__ import annotations

from typing import Any

import requests

from .embeddings import DEFAULT_OLLAMA_URL

DEFAULT_LLM_MODEL = "qwen3:1.7b"


class LLMError(RuntimeError):
    """Raised when Ollama generation cannot provide a usable answer."""


class OllamaLLM:
    """Small client for the local Qwen model; it never logs prompts or sources."""

    def __init__(self, model: str = DEFAULT_LLM_MODEL, base_url: str = DEFAULT_OLLAMA_URL,
                 timeout_seconds: float = 180.0, temperature: float = 0.1,
                 session: requests.Session | Any | None = None) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.temperature = temperature
        self.session = session or requests.Session()

    def generate(self, prompt: str, system: str) -> str:
        if not isinstance(prompt, str) or not prompt.strip():
            raise LLMError("Cannot generate from an empty prompt.")
        try:
            response = self.session.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "system": system,
                    "prompt": prompt,
                    "stream": False,
                    "think": False,
                    "options": {"temperature": self.temperature},
                },
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            payload = response.json()
        except requests.RequestException as error:
            raise LLMError(
                f"Cannot reach Ollama at {self.base_url}. Confirm Ollama is running and {self.model} is installed."
            ) from error
        except ValueError as error:
            raise LLMError("Ollama returned invalid JSON for generation.") from error
        answer = payload.get("response") if isinstance(payload, dict) else None
        if not isinstance(answer, str) or not answer.strip():
            raise LLMError("Ollama returned an empty generation response.")
        return answer.strip()
