from app import clear_history, diagnostic_rows, format_citation, history_entry, initialise_session_state, short_excerpt
from src.prompt_builder import SourceReference
from src.rag_pipeline import AnswerResult, INSUFFICIENT_EVIDENCE_RESPONSE
from src.retriever import RetrievedChunk


def source(page_start=None):
    return SourceReference("S1", "chunk-1", "source.md", "doc-1", 2, ("II. TEST",), page_start, page_start)


def chunk():
    return RetrievedChunk(1, "chunk-1", "doc-1", "source.md", 2, ("II. TEST",), None, None, "Texte source utile.", 0.12)


def test_citation_rendering_omits_missing_page_and_keeps_verified_page():
    assert "Page" not in format_citation(source())
    assert "Pages vérifiées : 4" in format_citation(source(4))


def test_diagnostic_formatting_and_empty_results():
    rows = diagnostic_rows([chunk()])
    assert rows[0]["Rang"] == 1
    assert rows[0]["Distance de recherche (plus faible = plus proche)"] == 0.12
    assert diagnostic_rows([]) == []
    assert short_excerpt("mot " * 100, 20).endswith("…")


def test_session_history_helpers_handle_insufficient_evidence():
    state = {}
    initialise_session_state(state)
    result = AnswerResult(INSUFFICIENT_EVIDENCE_RESPONSE, (), (chunk(),), True)
    state["conversation_history"].append(history_entry("Question", result))
    assert state["conversation_history"][0]["insufficient_evidence"] is True
    clear_history(state)
    assert state["conversation_history"] == []
