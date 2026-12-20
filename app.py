"""Professional French Streamlit workspace for the local grounded RAG pipeline."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, MutableMapping, Sequence

import streamlit as st

from src.embeddings import DEFAULT_EMBEDDING_MODEL
from src.llm_client import DEFAULT_LLM_MODEL, LLMError
from src.prompt_builder import SourceReference
from src.rag_pipeline import AnswerResult, RAGPipeline
from src.retriever import DEFAULT_PERSIST_DIRECTORY, DEFAULT_TOP_K, RetrievalError, RetrievedChunk
from src.vector_store import DEFAULT_COLLECTION_NAME, ChromaVectorStore

HISTORY_KEY = "conversation_history"
CURRENT_RESULT_KEY = "current_rag_result"
CURRENT_QUESTION_KEY = "current_rag_question"
PROJECT_ROOT = Path(__file__).resolve().parent


def initialise_session_state(state: MutableMapping[str, Any]) -> None:
    """Create session-scoped state without persisting conversations externally."""
    if HISTORY_KEY not in state:
        state[HISTORY_KEY] = []
    if CURRENT_RESULT_KEY not in state:
        state[CURRENT_RESULT_KEY] = None
    if CURRENT_QUESTION_KEY not in state:
        state[CURRENT_QUESTION_KEY] = None


def clear_history(state: MutableMapping[str, Any]) -> None:
    """Forget the current browser session's in-memory conversation history."""
    state[HISTORY_KEY] = []


def short_excerpt(text: str, limit: int = 360) -> str:
    """Return a compact diagnostic excerpt without changing source text meaning."""
    compact = " ".join(text.split())
    return compact if len(compact) <= limit else compact[:limit].rstrip() + "\u2026"


def format_citation(source: SourceReference) -> str:
    """Format only verified citation metadata; page values are omitted when null."""
    parts = [f"[{source.citation_id}] {source.source_filename}"]
    if source.sections:
        parts.append("Sections : " + " | ".join(source.sections))
    if source.page_start is not None:
        page = str(source.page_start) if source.page_end in (None, source.page_start) else f"{source.page_start}-{source.page_end}"
        parts.append(f"Pages v\u00e9rifi\u00e9es : {page}")
    parts.append(f"Passage : {source.chunk_id}")
    return " \u2014 ".join(parts)


def diagnostic_rows(chunks: tuple[RetrievedChunk, ...] | list[RetrievedChunk]) -> list[dict[str, str | int | float]]:
    """Create presentation-only retrieval diagnostics; distance is not confidence."""
    return [
        {
            "Rang": chunk.rank,
            "Fichier": chunk.source_filename,
            "Sections": " | ".join(chunk.sections) if chunk.sections else "Non renseign\u00e9e",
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


def active_document_names() -> list[str]:
    """Read only manifest-declared filenames for the local document navigator."""
    manifest_path = PROJECT_ROOT / "data" / "corpus_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        documents = manifest.get("active_documents", [])
        return [str(item) for item in documents if isinstance(item, str)]
    except (OSError, json.JSONDecodeError):
        return []


def document_format(filename: str) -> str:
    """Return a display-only format marker from an existing source filename."""
    suffix = Path(filename).suffix.lower()
    return {".md": "MD", ".pdf": "PDF", ".docx": "DOCX"}.get(suffix, "FICHIER")


def verified_pages(page_start: int | None, page_end: int | None) -> str | None:
    """Return page text only when page metadata is actually available."""
    if page_start is None:
        return None
    value = str(page_start) if page_end in (None, page_start) else f"{page_start}\u2013{page_end}"
    return f"Pages v\u00e9rifi\u00e9es : {value}"


def citation_chunk(source: SourceReference, chunks: Sequence[RetrievedChunk]) -> RetrievedChunk | None:
    """Find the actual retrieved passage supporting a validated citation."""
    return next((chunk for chunk in chunks if chunk.chunk_id == source.chunk_id), None)


def inject_styles() -> None:
    """Apply restrained workspace styling without affecting backend behavior."""
    st.markdown(
        """
        <style>
        :root { --ink:#242424; --muted:#64707d; --navy:#294764; --line:#e5e7eb; --paper:#ffffff; --canvas:#fafaf9; }
        .stApp { background:var(--canvas); color:var(--ink); font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; }
        .block-container { max-width:1280px; padding-top:1.25rem; padding-bottom:2.5rem; }
        [data-testid="stHeader"] { background:rgba(250,250,249,.94); border-bottom:1px solid var(--line); }
        [data-testid="stAppDeployButton"] { display:none; }
        section[data-testid="stSidebar"] { background:#ffffff; border-right:1px solid var(--line); }
        section[data-testid="stSidebar"][aria-expanded="true"] { min-width:272px; max-width:272px; }
        section[data-testid="stSidebar"] .block-container { padding:1rem .85rem 1.5rem; }
        .workspace-header { display:flex; justify-content:space-between; align-items:flex-start; gap:1rem; padding:0 0 1rem; border-bottom:1px solid var(--line); }
        .workspace-title { margin:0; font-size:1.48rem; font-weight:650; letter-spacing:-.015em; color:var(--ink); }
        .workspace-subtitle { margin:.2rem 0 0; color:var(--muted); font-size:.9rem; }
        .status-line { margin-top:.15rem; padding:.25rem .45rem; border:1px solid #cde0d2; border-radius:5px; background:#f5faf6; color:#386344; font-size:.78rem; white-space:nowrap; }
        .quiet-heading { margin:.1rem 0 .25rem; color:var(--ink); font-size:1.12rem; font-weight:650; }
        .quiet-copy { margin:0 0 .75rem; color:var(--muted); font-size:.9rem; line-height:1.5; }
        .question-context { margin:.85rem 0 .55rem; padding:.6rem .7rem; border-left:2px solid #9aa7b5; color:#46515e; background:#f7f8f8; font-size:.9rem; }
        div[data-testid="stForm"] { padding:.75rem; border:1px solid var(--line); border-radius:6px; background:var(--paper); }
        textarea { color:var(--ink) !important; background:#fff !important; border:1px solid #aab3bd !important; border-radius:5px !important; }
        textarea:focus { border-color:var(--navy) !important; box-shadow:0 0 0 1px var(--navy) !important; }
        .stFormSubmitButton > button, .stButton > button { min-height:2rem; padding:.28rem .72rem; border:1px solid var(--navy); border-radius:5px; background:var(--navy); color:#fff; font-size:.87rem; font-weight:600; }
        .stFormSubmitButton > button:hover, .stButton > button:hover { border-color:#20384f; background:#20384f; color:#fff; }
        .answer-paper { margin:.5rem 0 1rem; padding:.85rem .95rem; border:1px solid var(--line); border-radius:6px; background:#fff; color:var(--ink); line-height:1.6; }
        .answer-paper.refusal { border-left:3px solid #8b6b37; background:#fffdf8; }
        .answer-note { margin-bottom:.45rem; color:var(--navy); font-size:.8rem; font-weight:700; }
        .reference-title { margin:.1rem 0 .65rem; font-size:1rem; font-weight:650; color:var(--ink); }
        .reference-card { margin:0 0 .55rem; padding:.7rem; border:1px solid var(--line); border-radius:6px; background:#fff; }
        .reference-id { color:var(--navy); font-size:.8rem; font-weight:700; }
        .reference-file { margin:.12rem 0 .35rem; color:var(--ink); font-size:.88rem; font-weight:600; overflow-wrap:anywhere; }
        .reference-meta { color:var(--muted); font-size:.79rem; line-height:1.5; overflow-wrap:anywhere; }
        .reference-excerpt { margin-top:.45rem; padding-top:.45rem; border-top:1px solid var(--line); color:#46515e; font-size:.82rem; line-height:1.45; }
        .sidebar-brand { margin:0 0 .95rem; }
        .sidebar-brand strong { display:block; color:var(--ink); font-size:.98rem; }
        .sidebar-brand span { color:var(--muted); font-size:.78rem; }
        .sidebar-section { margin:.8rem 0 .35rem; color:#46515e; font-size:.76rem; font-weight:700; letter-spacing:.03em; }
        .document-row { display:flex; justify-content:space-between; gap:.4rem; margin:.2rem 0; padding:.22rem 0; color:#374151; font-size:.83rem; }
        .document-name { min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
        .document-type { flex:0 0 auto; color:#596879; font-size:.72rem; }
        .sidebar-meta { color:#52606d; font-size:.8rem; line-height:1.6; overflow-wrap:anywhere; }
        [data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:5px; overflow:hidden; }
        section[data-testid="stSidebar"] .stButton > button { width:auto; background:#fff; color:var(--navy); border-color:#aab3bd; font-size:.8rem; }
        #MainMenu, footer { visibility:hidden; }
        @media (max-width: 900px) {
          .block-container { padding:1rem .85rem 2rem; }
          .workspace-header { display:block; }
          .status-line { display:inline-block; margin-top:.65rem; }
        }
        @media (max-width: 680px) {
          section[data-testid="stSidebar"][aria-expanded="true"] { min-width:250px; max-width:250px; }
          .workspace-title { font-size:1.3rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_document_navigator(documents: Sequence[str]) -> None:
    """Render a passive navigator; it never implies retrieval filtering."""
    st.markdown('<div class="sidebar-section">Documents index\u00e9s</div>', unsafe_allow_html=True)
    if not documents:
        st.caption("Manifest local indisponible.")
        return
    for filename in documents:
        safe_filename = html.escape(filename, quote=True)
        st.markdown(
            f'<div class="document-row" title="{safe_filename}"><span class="document-name">{safe_filename}</span><span class="document-type">{document_format(filename)}</span></div>',
            unsafe_allow_html=True,
        )
    with st.expander("M\u00e9tadonn\u00e9es des documents"):
        for filename in documents:
            st.caption(f"{document_format(filename)} \u2014 {filename}")


def render_history(history: list[dict[str, Any]]) -> None:
    """Render session-only history without adding nonfunctional navigation."""
    st.markdown('<div class="sidebar-section">Historique</div>', unsafe_allow_html=True)
    if not history:
        st.caption("Aucune question dans cette session.")
        return
    for index, item in enumerate(reversed(history), start=1):
        label = item["question"] if len(item["question"]) <= 58 else item["question"][:55] + "\u2026"
        with st.expander(f"{index}. {label}"):
            st.write(item["answer"])
            for source in item["citations"]:
                st.caption(format_citation(source))


def render_sidebar(status: dict[str, str | int], history: list[dict[str, Any]]) -> None:
    """Render the document navigator, session controls, and compact system data."""
    with st.sidebar:
        st.markdown(
            '<div class="sidebar-brand"><strong>Analyse documentaire</strong><span>Espace de recherche documentaire</span></div>',
            unsafe_allow_html=True,
        )
        render_document_navigator(active_document_names())
        st.divider()
        render_history(history)
        if st.button("Effacer l'historique"):
            clear_history(st.session_state)
            st.session_state[CURRENT_RESULT_KEY] = None
            st.session_state[CURRENT_QUESTION_KEY] = None
            st.rerun()
        st.divider()
        with st.expander("Informations syst\u00e8me"):
            st.markdown(
                f'<div class="sidebar-meta">Mod\u00e8le d\'embedding : {html.escape(str(status["embedding_model"]))}<br>Mod\u00e8le de g\u00e9n\u00e9ration : {html.escape(str(status["llm_model"]))}<br>Collection : {DEFAULT_COLLECTION_NAME}<br>Dimensions : {status["embedding_dimension"]}<br>Top-k : {status["top_k"]}<br>Index : {status["source_documents"]} documents, {status["indexed_chunks"]} passages</div>',
                unsafe_allow_html=True,
            )


def render_composer() -> str | None:
    """Render the compact question form and return a submitted question, if any."""
    with st.form("question_form", clear_on_submit=False):
        question = st.text_area(
            "Question documentaire",
            placeholder="Saisissez une question pr\u00e9cise sur les documents index\u00e9s.",
            height=90,
            help="Les r\u00e9ponses sont limit\u00e9es aux passages effectivement r\u00e9cup\u00e9r\u00e9s.",
        )
        submitted = st.form_submit_button("Rechercher")
    if submitted and not question.strip():
        st.warning("Saisissez une question avant de lancer la recherche.")
        return None
    return question.strip() if submitted else None


def render_answer(result: AnswerResult) -> None:
    """Render the exact backend answer without rewording it in the frontend."""
    answer = html.escape(result.answer).replace("\n", "<br>")
    if result.insufficient_evidence:
        st.markdown(
            f'<div class="answer-paper refusal"><div class="answer-note">Preuves insuffisantes dans les passages r\u00e9cup\u00e9r\u00e9s</div>{answer}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(f'<div class="answer-paper">{answer}</div>', unsafe_allow_html=True)


def render_reference_panel(result: AnswerResult) -> None:
    """Show cited sources separately from the wider retrieved Top-k set."""
    st.markdown('<div class="reference-title">Sources et r\u00e9f\u00e9rences</div>', unsafe_allow_html=True)
    if not result.citations:
        st.caption("Aucune source cit\u00e9e : la r\u00e9ponse n'est pas consid\u00e9r\u00e9e comme suffisamment \u00e9tay\u00e9e.")
        return
    for source in result.citations:
        chunk = citation_chunk(source, result.retrieved_chunks)
        pages = verified_pages(source.page_start, source.page_end)
        metadata = [f"Format : {document_format(source.source_filename)}", f"Passage : {source.chunk_id}"]
        if pages:
            metadata.append(pages)
        if source.sections:
            metadata.append("Sections : " + " | ".join(source.sections))
        excerpt = short_excerpt(chunk.text, 260) if chunk else "Extrait non disponible dans le r\u00e9sultat de recherche."
        st.markdown(
            f'<article class="reference-card"><div class="reference-id">[{source.citation_id}]</div><div class="reference-file">{html.escape(source.source_filename)}</div><div class="reference-meta">{html.escape(" \u2014 ".join(metadata))}</div><div class="reference-excerpt">{html.escape(excerpt)}</div></article>',
            unsafe_allow_html=True,
        )


def render_diagnostics(result: AnswerResult) -> None:
    """Keep real retrieved passages inspectable without treating distance as confidence."""
    with st.expander("D\u00e9tails de la recherche \u2014 Top-k"):
        st.caption("Les distances affich\u00e9es sont des distances Chroma : plus faibles signifie plus proches. Elles ne sont pas des scores de confiance.")
        rows = diagnostic_rows(result.retrieved_chunks)
        if rows:
            st.dataframe(rows, width="stretch", hide_index=True)
        else:
            st.info("Aucun passage n'a \u00e9t\u00e9 r\u00e9cup\u00e9r\u00e9.")


def render_workspace(result: AnswerResult | None, question: str | None) -> None:
    """Render an empty research state or a sourced answer workspace."""
    if result is None:
        st.markdown('<div class="quiet-heading">Interroger les documents</div>', unsafe_allow_html=True)
        st.markdown('<p class="quiet-copy">Posez une question sur les exigences, d\u00e9lais ou prescriptions techniques des documents index\u00e9s.</p>', unsafe_allow_html=True)
        st.caption("Exemple : Quelle est la temp\u00e9rature du fluide \u00e0 la sortie ?")
        return

    answer_column, reference_column = st.columns([1.55, 0.95], gap="large")
    with answer_column:
        st.markdown('<div class="quiet-heading">R\u00e9ponse</div>', unsafe_allow_html=True)
        if question:
            st.markdown(f'<div class="question-context">Question : {html.escape(question)}</div>', unsafe_allow_html=True)
        render_answer(result)
    with reference_column:
        render_reference_panel(result)
    render_diagnostics(result)


def run_app() -> None:
    st.set_page_config(page_title="Analyse documentaire", layout="wide", initial_sidebar_state="expanded")
    initialise_session_state(st.session_state)
    inject_styles()

    try:
        status = runtime_status()
    except Exception as error:
        st.error(f"Index ChromaDB indisponible : {error}")
        st.info("V\u00e9rifiez que l'index local existe et que ses d\u00e9pendances sont disponibles, puis relancez l'application.")
        st.stop()

    render_sidebar(status, st.session_state[HISTORY_KEY])
    st.markdown(
        f'<header class="workspace-header"><div><h1 class="workspace-title">Analyse documentaire</h1><p class="workspace-subtitle">Assistant RAG pour cahiers des charges</p></div><span class="status-line">Index disponible \u00b7 {status["source_documents"]} documents \u00b7 {status["indexed_chunks"]} passages</span></header>',
        unsafe_allow_html=True,
    )

    submitted_question = render_composer()
    if submitted_question is not None:
        try:
            with st.spinner("Recherche des passages et g\u00e9n\u00e9ration de la r\u00e9ponse…"):
                result = get_pipeline().answer_question(submitted_question)
            st.session_state[HISTORY_KEY].append(history_entry(submitted_question, result))
            st.session_state[CURRENT_RESULT_KEY] = result
            st.session_state[CURRENT_QUESTION_KEY] = submitted_question
        except (RetrievalError, LLMError, ValueError) as error:
            st.error(f"Service RAG indisponible ou r\u00e9ponse impossible : {error}")
        except Exception as error:
            st.error(f"Erreur applicative inattendue : {error}")

    render_workspace(st.session_state[CURRENT_RESULT_KEY], st.session_state[CURRENT_QUESTION_KEY])


if __name__ == "__main__":
    run_app()
