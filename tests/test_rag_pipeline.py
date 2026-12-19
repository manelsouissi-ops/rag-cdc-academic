import pytest

from src.llm_client import LLMError
from src.rag_pipeline import INSUFFICIENT_EVIDENCE_RESPONSE, RAGPipeline
from src.retriever import RetrievedChunk


def hit(text, chunk_id="chunk-1"):
    return RetrievedChunk(1, chunk_id, "doc-1", "source.md", 0, ("I. TEST",), None, None, text, 0.1)


class FakeGenerator:
    model = "qwen3:1.7b"

    def __init__(self, answer="Réponse fondée. [S1]", error=None):
        self.answer = answer
        self.error = error
        self.calls = []

    def generate(self, prompt, system):
        self.calls.append((prompt, system))
        if self.error:
            raise self.error
        return self.answer


def test_pipeline_returns_only_retrieved_citations():
    generator = FakeGenerator("La température est de 27 °C. [S1]")
    pipeline = RAGPipeline(retriever=lambda q, k: [hit("Température fluide sortie 27 °C prescriptions techniques")], generator=generator)
    result = pipeline.answer_question("Quelle température du fluide à la sortie des prescriptions techniques ?")
    assert result.insufficient_evidence is False
    assert [source.chunk_id for source in result.citations] == ["chunk-1"]
    assert generator.calls


def test_pipeline_accepts_french_singular_plural_evidence_match():
    pipeline = RAGPipeline(
        retriever=lambda q, k: [hit("Le consultant possède une compétence en SIG pour le bassin versant de Ketchi.")],
        generator=FakeGenerator("Une compétence en SIG est demandée. [S1]"),
    )
    result = pipeline.answer_question("Quelles compétences possède le consultant pour le bassin versant de Ketchi ?")
    assert result.insufficient_evidence is False


def test_pipeline_refuses_missing_evidence_and_empty_retrieval_without_calling_llm():
    generator = FakeGenerator()
    pipeline = RAGPipeline(retriever=lambda q, k: [hit("Projet consultant paiement")], generator=generator)
    result = pipeline.answer_question("Quel est le budget total du projet ?")
    assert result.answer == INSUFFICIENT_EVIDENCE_RESPONSE
    assert result.insufficient_evidence is True
    assert not generator.calls
    empty = RAGPipeline(retriever=lambda q, k: [], generator=generator).answer_question("Question réelle")
    assert empty.insufficient_evidence is True


def test_pipeline_refuses_missing_or_fabricated_citations():
    source = [hit("Température fluide sortie 27 °C prescriptions techniques")]
    no_citation = RAGPipeline(retriever=lambda q, k: source, generator=FakeGenerator("27 °C")).answer_question("Quelle température du fluide à la sortie des prescriptions techniques ?")
    assert no_citation.insufficient_evidence is True
    fabricated = RAGPipeline(retriever=lambda q, k: source, generator=FakeGenerator("27 °C [S99]")).answer_question("Quelle température du fluide à la sortie des prescriptions techniques ?")
    assert fabricated.insufficient_evidence is True
    assert fabricated.invalid_citation_ids == ("99",)


@pytest.mark.parametrize("citation", ["[S1]", "source S1", "［Ｓ1］"])
def test_pipeline_accepts_normalized_retrieved_source_ids(citation):
    source = [hit("Température fluide sortie 27 °C prescriptions techniques")]
    result = RAGPipeline(retriever=lambda q, k: source, generator=FakeGenerator(f"27 °C {citation}")).answer_question(
        "Quelle température du fluide à la sortie des prescriptions techniques ?"
    )
    assert result.insufficient_evidence is False
    assert [item.citation_id for item in result.citations] == ["S1"]


def test_pipeline_propagates_llm_failure_and_rejects_empty_question():
    pipeline = RAGPipeline(retriever=lambda q, k: [hit("Température fluide sortie 27 °C prescriptions techniques")], generator=FakeGenerator(error=LLMError("offline")))
    with pytest.raises(LLMError):
        pipeline.answer_question("Quelle température du fluide à la sortie des prescriptions techniques ?")
    with pytest.raises(ValueError):
        pipeline.answer_question(" ")
