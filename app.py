"""French Streamlit interface for the local grounded RAG pipeline."""

from __future__ import annotations

from typing import Any, MutableMapping

import streamlit as st

from src.embeddings import DEFAULT_EMBEDDING_MODEL
from src.llm_client import DEFAULT_LLM_MODEL, LLMError
from src.prompt_builder import SourceReference
from src.rag_pipeline import AnswerResult, RAGPipeline
from src.retriever import DEFAULT_PERSIST_DIRECTORY, DEFAULT_TOP_K, RetrievalError, RetrievedChunk
from src.vector_store import DEFAULT_COLLECTION_NAME, ChromaVectorStore

HISTORY_KEY = "conversation_history"


def initialise_session_state(state: MutableMapping[str, Any]) -> None:
    """Create session-scoped state without persisting conversations externally."""
    if HISTORY_KEY not in state:
        state[HISTORY_KEY] = []


def clear_history(state: MutableMapping[str, Any]) -> None:
    """Forget the current browser session's in-memory conversation history."""
    state[HISTORY_KEY] = []


def short_excerpt(text: str, limit: int = 360) -> str:
    """Return a compact diagnostic excerpt without changing source text meaning."""
    compact = " ".join(text.split())
    return compact if len(compact) <= limit else compact[:limit].rstrip() + "…"


def format_citation(source: SourceReference) -> str:
    """Format only verified citation metadata; page values are omitted when null."""
    parts = [f"[{source.citation_id}] {source.source_filename}"]
    if source.sections:
        parts.append("Sections : " + " | ".join(source.sections))
    if source.page_start is not None:
        page = str(source.page_start) if source.page_end in (None, source.page_start) else f"{source.page_start}-{source.page_end}"
        parts.append(f"Pages vérifiées : {page}")
    parts.append(f"Passage : {source.chunk_id}")
    return " — ".join(parts)


def diagnostic_rows(chunks: tuple[RetrievedChunk, ...] | list[RetrievedChunk]) -> list[dict[str, str | int | float]]:
    """Create presentation-only retrieval diagnostics; distance is not confidence."""
    return [
        {
            "Rang": chunk.rank,
            "Fichier": chunk.source_filename,
            "Sections": " | ".join(chunk.sections) if chunk.sections else "Non renseignée",
            "Passage": chunk.chunk_id,
            "Distance de recherche (plus faible = plus proche)": chunk.distance,
            "Extrait": short_excerpt(chunk.text),
        }
        for chunk in chunks
    ]


def history_entry(question: str, result: AnswerResult) -> dict[str, Any]:
    """Keep UI history structured and limited to the active Streamlit session."""
    return {
        "question": question,
        "answer": result.answer,
        "citations": list(result.citations),
        "chunks": list(result.retrieved_chunks),
        "insufficient_evidence": result.insufficient_evidence,
    }


@st.cache_resource(show_spinner=False)
def get_pipeline() -> RAGPipeline:
    return RAGPipeline()


def runtime_status() -> dict[str, str | int]:
    """Read verified collection state for display, without creating or modifying it."""
    store = ChromaVectorStore(DEFAULT_PERSIST_DIRECTORY, DEFAULT_COLLECTION_NAME, create_if_missing=False)
    profile = store.index_profile()
    return {
        "embedding_model": profile.embedding_model or DEFAULT_EMBEDDING_MODEL,
        "embedding_dimension": profile.embedding_dimension or "inconnue",
        "llm_model": DEFAULT_LLM_MODEL,
        "indexed_chunks": profile.count,
        "source_documents": store.source_document_count(),
        "top_k": DEFAULT_TOP_K,
    }


def render_result(result: AnswerResult) -> None:
    if result.insufficient_evidence:
        st.warning(result.answer)
    else:
        st.success("Réponse fondée sur les passages récupérés")
        st.write(result.answer)
    if result.citations:
        st.subheader("Sources citées")
        for source in result.citations:
            st.markdown(f"- {format_citation(source)}")
    with st.expander("Diagnostic : passages récupérés (Top-k)"):
        rows = diagnostic_rows(result.retrieved_chunks)
        if rows:
            st.dataframe(rows, width="stretch", hide_index=True)
        else:
            st.info("Aucun passage récupéré.")


def render_history(history: list[dict[str, Any]]) -> None:
    if not history:
        return
    st.divider()
    st.subheader("Historique de cette session")
    for index, item in enumerate(reversed(history), start=1):
        with st.expander(f"Question précédente {index} : {item['question']}"):
            if item["insufficient_evidence"]:
                st.warning(item["answer"])
            else:
                st.write(item["answer"])
            for source in item["citations"]:
                st.markdown(f"- {format_citation(source)}")


def run_app() -> None:
    st.set_page_config(page_title="Assistant documentaire RAG", page_icon="📚", layout="wide")
    initialise_session_state(st.session_state)
    st.title("Assistant documentaire RAG — Analyse de cahiers des charges")
    st.caption("Réponses locales fondées sur les passages récupérés ; la distance de recherche n'est pas une probabilité.")
    try:
        status = runtime_status()
    except Exception as error:
        st.error(f"Index ChromaDB indisponible : {error}")
        st.stop()
    metrics = st.columns(5)
    metrics[0].metric("Modèle d'embedding", str(status["embedding_model"]))
    metrics[1].metric("Dimension", str(status["embedding_dimension"]))
    metrics[2].metric("LLM local", str(status["llm_model"]))
    metrics[3].metric("Passages indexés", int(status["indexed_chunks"]))
    metrics[4].metric("Documents", int(status["source_documents"]))
    st.caption(f"Top-k configuré : {status['top_k']}")

    with st.sidebar:
        st.header("Session")
        st.write("Les échanges restent en mémoire uniquement pendant cette session navigateur.")
        if st.button("Effacer l'historique"):
            clear_history(st.session_state)
            st.rerun()

    with st.form("question_form"):
        question = st.text_area("Votre question", placeholder="Ex. Quelle est la température du fluide à la sortie ?")
        submitted = st.form_submit_button("Obtenir une réponse")
    if submitted:
        if not question.strip():
            st.warning("Saisissez une question avant de lancer la recherche.")
        else:
            try:
                with st.spinner("Recherche des passages et génération de la réponse…"):
                    result = get_pipeline().answer_question(question)
                st.session_state[HISTORY_KEY].append(history_entry(question, result))
                render_result(result)
            except (RetrievalError, LLMError, ValueError) as error:
                st.error(f"Service RAG indisponible ou réponse impossible : {error}")
            except Exception as error:
                st.error(f"Erreur applicative inattendue : {error}")
    render_history(st.session_state[HISTORY_KEY])


if __name__ == "__main__":
    run_app()
