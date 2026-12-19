"""Execute the verified provisional university evaluation set without changing RAG settings."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rag_pipeline import AnswerResult, RAGPipeline

QUESTIONS_PATH = ROOT / "tests" / "evaluation_questions.json"
EVIDENCE_DIRECTORY = ROOT / "evidence" / "phase9_evaluation"


def relevance(expected: list[str], result: AnswerResult) -> str:
    if not expected:
        return "Oui" if result.insufficient_evidence else "Non"
    found = {chunk.chunk_id for chunk in result.retrieved_chunks} & set(expected)
    return "Oui" if len(found) == len(expected) else "Partiel" if found else "Non"


def source_correctness(expected: list[str], result: AnswerResult) -> str:
    if not expected:
        return "Oui" if result.insufficient_evidence and not result.citations else "Non"
    cited = {source.chunk_id for source in result.citations}
    return "Oui" if cited and cited <= set(expected) else "Non"


def main() -> int:
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))["tests"]
    pipeline = RAGPipeline()
    rows: list[dict[str, object]] = []
    for test in questions:
        try:
            result = pipeline.answer_question(test["question"])
            rows.append({
                "test": test["id"], "question": test["question"], "expected_answer": test["expected_answer"],
                "actual_answer": result.answer,
                "retrieved_top_k": [
                    {"rank": chunk.rank, "chunk_id": chunk.chunk_id, "source_filename": chunk.source_filename,
                     "sections": list(chunk.sections), "distance": chunk.distance}
                    for chunk in result.retrieved_chunks
                ],
                "supporting_chunks": test["supporting_chunks"],
                "actual_citations": [
                    {"source_id": source.citation_id, "chunk_id": source.chunk_id,
                     "source_filename": source.source_filename, "sections": list(source.sections)}
                    for source in result.citations
                ],
                "retrieval_relevance": relevance(test["supporting_chunks"], result),
                "source_correctness": source_correctness(test["supporting_chunks"], result),
                "insufficient_evidence": result.insufficient_evidence,
                "invalid_citation_ids": list(result.invalid_citation_ids),
            })
        except Exception as error:
            rows.append({"test": test["id"], "question": test["question"], "error": str(error)})
    report = {"evaluation_set_is_provisional": True, "results": rows}
    EVIDENCE_DIRECTORY.mkdir(parents=True, exist_ok=True)
    (EVIDENCE_DIRECTORY / "evaluation_results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=True, indent=2))
    return 0 if all("error" not in row for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
