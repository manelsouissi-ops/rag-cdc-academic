"""Local, source-confidential Phase 7 diagnostics for false RAG refusals."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.embeddings import DEFAULT_OLLAMA_URL
from src.llm_client import DEFAULT_LLM_MODEL
from src.prompt_builder import build_augmented_prompt
from src.rag_pipeline import _citation_ids, evidence_is_sufficient
from src.retriever import retrieve

EVIDENCE_DIRECTORY = ROOT / "evidence" / "phase7_reliability"
QUESTIONS = [
    {
        "id": "P2", "question": "Quelle est la température du fluide à la sortie dans les prescriptions techniques ?",
        "expected_chunk": "cptp-tataouine-affdeadcdf-chunk-0002-09fbc1b256",
    },
    {
        "id": "P3", "question": "Quelles compétences sont demandées au consultant pour le bassin versant de Ketchi ?",
        "expected_chunk": "tdr-ketchi-04a5326178-chunk-0002-642153ac95",
    },
]


def generate_raw(prompt: str, system: str) -> dict[str, object]:
    """Use Ollama's supported seed option to repeat the same diagnostic settings."""
    response = requests.post(
        f"{DEFAULT_OLLAMA_URL}/api/generate",
        json={
            "model": DEFAULT_LLM_MODEL, "system": system, "prompt": prompt,
            "stream": False, "think": False,
            "options": {"temperature": 0, "seed": 42},
        },
        timeout=180,
    )
    response.raise_for_status()
    return response.json()


def main() -> int:
    detailed: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []
    for item in QUESTIONS:
        chunks = retrieve(item["question"], top_k=4)
        augmented = build_augmented_prompt(item["question"], chunks)
        runs = []
        for attempt in range(1, 4):
            payload = generate_raw(augmented.prompt, augmented.system)
            raw = payload.get("response")
            parsed = raw.strip() if isinstance(raw, str) else None
            citations = _citation_ids(parsed or "")
            valid = {source.citation_id[1:] for source in augmented.sources}
            invalid = [citation for citation in citations if citation not in valid]
            runs.append({
                "attempt": attempt, "raw_ollama_payload": payload, "parsed_response": parsed,
                "citation_ids": list(citations), "invalid_citation_ids": invalid,
                "citation_validation_passes": bool(citations) and not invalid,
            })
        detailed.append({
            **item,
            "evidence_gate_passes": evidence_is_sufficient(item["question"], chunks),
            "retrieved": [
                {"rank": chunk.rank, "chunk_id": chunk.chunk_id, "source_filename": chunk.source_filename,
                 "sections": list(chunk.sections), "distance": chunk.distance}
                for chunk in chunks
            ],
            "constructed_prompt": {"system": augmented.system, "prompt": augmented.prompt},
            "runs": runs,
        })
        summaries.append({
            "id": item["id"], "expected_chunk_retrieved": any(chunk.chunk_id == item["expected_chunk"] for chunk in chunks),
            "evidence_gate_passes": evidence_is_sufficient(item["question"], chunks),
            "raw_responses_identical": len({run["parsed_response"] for run in runs}) == 1,
            "citation_validation": [run["citation_validation_passes"] for run in runs],
        })
    EVIDENCE_DIRECTORY.mkdir(parents=True, exist_ok=True)
    (EVIDENCE_DIRECTORY / "diagnostic_raw.json").write_text(
        json.dumps(detailed, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (EVIDENCE_DIRECTORY / "diagnostic_summary.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summaries, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
