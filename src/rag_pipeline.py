"""Grounded Phase 5 RAG orchestration: retrieve, augment, generate, validate citations."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Protocol, Sequence

from .llm_client import LLMError, OllamaLLM
from .prompt_builder import AugmentedPrompt, SourceReference, build_augmented_prompt
from .retriever import RetrievedChunk, RetrievalError, retrieve

INSUFFICIENT_EVIDENCE_RESPONSE = "Je ne dispose pas d'informations suffisantes dans les documents fournis pour répondre à cette question."
STOP_WORDS = {
    "a", "au", "aux", "ce", "ces", "dans", "de", "des", "du", "en", "est", "et", "il", "la", "le", "les",
    "l", "par", "pour", "que", "quel", "quelle", "quelles", "qui", "son", "sur", "un", "une", "avec", "aujourd",
    "sont", "demandee", "demande",
}


class Retriever(Protocol):
    def __call__(self, query: str, top_k: int = 4) -> list[RetrievedChunk]: ...


class Generator(Protocol):
    model: str

    def generate(self, prompt: str, system: str) -> str: ...


@dataclass(frozen=True)
class AnswerResult:
    answer: str
    citations: tuple[SourceReference, ...]
    retrieved_chunks: tuple[RetrievedChunk, ...]
    insufficient_evidence: bool
    invalid_citation_ids: tuple[str, ...] = ()


def _normalized_words(text: str) -> set[str]:
    folded = unicodedata.normalize("NFKD", text.casefold())
    folded = "".join(char for char in folded if not unicodedata.combining(char))
    words = re.findall(r"[a-z0-9]{4,}", folded)
    # Minimal plural normalization keeps the evidence gate conservative while
    # accepting common French singular/plural pairs (compétence/compétences).
    normalized = {word[:-1] if word.endswith("s") else word for word in words}
    return {word for word in normalized if word not in STOP_WORDS}


def evidence_is_sufficient(question: str, chunks: Sequence[RetrievedChunk]) -> bool:
    """Conservative lexical corroboration gate; it is not a distance threshold."""
    question_terms = _normalized_words(question)
    if not question_terms or not chunks:
        return False
    source_terms = _normalized_words(" ".join(chunk.text for chunk in chunks))
    matches = question_terms & source_terms
    return len(matches) >= 2 and len(matches) / len(question_terms) >= 0.75


def _citation_ids(answer: str) -> tuple[str, ...]:
    # Qwen may emit full-width brackets/letters or prose such as "source S1".
    # NFKC normalizes the former; the latter remains a strict source-ID token.
    normalized = unicodedata.normalize("NFKC", answer)
    matches = re.findall(r"\[S(\d+)\]|(?<![A-Z0-9])S(\d+)(?![A-Z0-9])", normalized, re.IGNORECASE)
    return tuple(dict.fromkeys(first or second for first, second in matches))


class RAGPipeline:
    """Minimal grounded generation pipeline with validated, retrieved-only citations."""

    def __init__(self, retriever: Retriever = retrieve, generator: Generator | None = None, top_k: int = 4) -> None:
        self.retriever = retriever
        self.generator = generator or OllamaLLM()
        self.top_k = top_k

    def answer_question(self, question: str) -> AnswerResult:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("A nonempty question is required.")
        try:
            chunks = tuple(self.retriever(question.strip(), self.top_k))
        except RetrievalError:
            raise
        if not evidence_is_sufficient(question, chunks):
            return AnswerResult(INSUFFICIENT_EVIDENCE_RESPONSE, (), chunks, True)
        prompt = build_augmented_prompt(question, chunks)
        try:
            answer = self.generator.generate(prompt.prompt, prompt.system)
        except LLMError:
            raise
        citation_ids = _citation_ids(answer)
        valid_ids = {source.citation_id for source in prompt.sources}
        invalid_ids = tuple(citation_id for citation_id in citation_ids if f"S{citation_id}" not in valid_ids)
        if invalid_ids or not citation_ids:
            return AnswerResult(INSUFFICIENT_EVIDENCE_RESPONSE, (), chunks, True, invalid_ids)
        citations = tuple(source for source in prompt.sources if source.citation_id[1:] in citation_ids)
        return AnswerResult(answer, citations, chunks, False)


def answer_question(question: str) -> AnswerResult:
    """Answer a question from the existing local index, with retrieved-only citations."""
    return RAGPipeline().answer_question(question)
