"""Run local Phase 5 grounded-answer diagnostics using provisional questions."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.llm_client import DEFAULT_LLM_MODEL
from src.rag_pipeline import AnswerResult, RAGPipeline

EVIDENCE_DIRECTORY = ROOT / "evidence" / "phase5_generation"
QUESTIONS = [
    {"id": "P1", "question": "Quelle est la durée de validité de l'offre dans le CCAP ?", "topic": "CCAP validity"},
    {"id": "P2", "question": "Quelle est la température du fluide à la sortie dans les prescriptions techniques ?", "topic": "CPTP technical requirement"},
    {"id": "P3", "question": "Quelles compétences sont demandées au consultant pour le bassin versant de Ketchi ?", "topic": "Ketchi qualifications"},
    {"id": "P4", "question": "Quelles exigences concernent les conduites et stations de pompage de saumure à Tataouine ?", "topic": "combined Tataouine"},
    {"id": "P5", "question": "Quel est le budget total du projet ?", "topic": "absent information"},
]


def serialise_result(item: dict[str, str], result: AnswerResult) -> dict[str, object]:
    return {
        **item,
        "answer": result.answer,
        "retrieved_chunk_ids": [chunk.chunk_id for chunk in result.retrieved_chunks],
        "cited_source_ids": [citation.citation_id for citation in result.citations],
        "cited_chunk_ids": [citation.chunk_id for citation in result.citations],
        "insufficient_evidence": result.insufficient_evidence,
        "invalid_citation_ids": list(result.invalid_citation_ids),
        "grounding_status": "refused_for_insufficient_evidence" if result.insufficient_evidence else "citations_limited_to_retrieved_sources",
    }


def main() -> int:
    pipeline = RAGPipeline()
    rows: list[dict[str, object]] = []
    for item in QUESTIONS:
        try:
            rows.append(serialise_result(item, pipeline.answer_question(item["question"])))
        except Exception as error:
            rows.append({**item, "status": "failed", "error": str(error)})
    report = {
        "llm_model": DEFAULT_LLM_MODEL,
        "questions_are_provisional": True,
        "citation_format": "[S1] maps only to a retrieved passage",
        "results": rows,
    }
    EVIDENCE_DIRECTORY.mkdir(parents=True, exist_ok=True)
    (EVIDENCE_DIRECTORY / "generation_results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    # Keep console output safe on Windows code pages; the local JSON evidence
    # above retains the original Unicode model response.
    print(json.dumps(report, ensure_ascii=True, indent=2))
    return 0 if all("error" not in row for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
