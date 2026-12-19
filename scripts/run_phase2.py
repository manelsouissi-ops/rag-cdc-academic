"""Run local loading, preprocessing, and chunking without indexing data."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.chunker import chunk_documents
from src.corpus import load_active_document_paths
from src.document_loader import DocumentLoadError, load_document
from src.preprocessing import preprocess_documents

OUTPUT_DIR = ROOT / "data" / "chunking_output"
TARGET_TOKENS = 600
OVERLAP_TOKENS = 50


def main() -> int:
    paths = load_active_document_paths(ROOT)
    warnings: list[str] = []
    errors: list[str] = []
    records = []
    for path in paths:
        try:
            records.extend(load_document(path))
        except DocumentLoadError as error:
            errors.append(str(error))
    cleaned = preprocess_documents(records)
    chunks = chunk_documents(cleaned, target_tokens=TARGET_TOKENS, overlap_tokens=OVERLAP_TOKENS)
    comparison = {
        overlap: chunk_documents(cleaned, target_tokens=TARGET_TOKENS, overlap_tokens=overlap)
        for overlap in (90, OVERLAP_TOKENS)
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUTPUT_DIR / "chunks.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
    chunks_by_document = Counter(chunk.source_filename for chunk in chunks)
    lengths = [chunk.token_count for chunk in chunks]
    statistics = {
        "documents_processed": len({record.document_id for record in cleaned}),
        "characters_extracted": sum(len(record.text) for record in cleaned),
        "chunks_per_document": dict(sorted(chunks_by_document.items())),
        "total_chunks": len(chunks),
        "chunk_token_length": {
            "minimum": min(lengths) if lengths else 0,
            "average": round(sum(lengths) / len(lengths), 2) if lengths else 0,
            "maximum": max(lengths) if lengths else 0,
        },
        "configuration": {
            "target_tokens": TARGET_TOKENS,
            "overlap_tokens": OVERLAP_TOKENS,
            "token_counting": "whitespace-delimited approximation",
        },
        "warnings": warnings,
        "errors": errors,
    }
    source_token_counts = Counter(token for record in cleaned for token in record.text.split())
    chunk_token_counts = Counter(token for chunk in chunks for token in chunk.text.split())
    source_tokens = sum(source_token_counts.values())
    missing_token_occurrences = sum(
        max(0, count - chunk_token_counts[token]) for token, count in source_token_counts.items()
    )
    statistics["text_coverage"] = {
        "source_token_occurrences": source_tokens,
        "missing_token_occurrences": missing_token_occurrences,
        "complete": missing_token_occurrences == 0,
    }
    (OUTPUT_DIR / "statistics.json").write_text(
        json.dumps(statistics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    quality_lines = [
        "# Local chunk-quality report",
        "",
        f"- Documents processed: {statistics['documents_processed']}",
        f"- Selected configuration: {TARGET_TOKENS} approximate tokens, {OVERLAP_TOKENS}-token overlap.",
        f"- Source-token coverage: {source_tokens} source-token occurrences; {missing_token_occurrences} missing; complete: {missing_token_occurrences == 0}.",
        "",
        "## Overlap comparison",
        "",
        "| Overlap | Chunks | Repeated tokens |",
        "| ---: | ---: | ---: |",
    ]
    for overlap, candidate_chunks in comparison.items():
        repeated = sum(chunk.token_count for chunk in candidate_chunks) - source_tokens
        quality_lines.append(f"| {overlap} | {len(candidate_chunks)} | {repeated} |")
    quality_lines.extend(["", "## Representative local examples", ""])
    examples = [
        next(chunk for chunk in chunks if chunk.section and "S O M M A I R E" not in chunk.text),
        chunks[-1],
    ]
    for chunk in examples:
        excerpt = " ".join(chunk.text.split())[:240]
        quality_lines.append(f"- `{chunk.chunk_id}` - `{chunk.source_filename}`, sections: {list(chunk.section)}. Excerpt: {excerpt}")
    quality_lines.append("")
    (OUTPUT_DIR / "chunk_quality_report.md").write_text("\n".join(quality_lines), encoding="utf-8")
    print(json.dumps(statistics, ensure_ascii=False, indent=2))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
