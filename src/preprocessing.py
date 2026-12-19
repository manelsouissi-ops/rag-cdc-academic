"""Minimal, non-generative source-text normalization."""

from __future__ import annotations

import re
from collections.abc import Iterable

from .models import SourceDocument

PAGE_ARTIFACT_PATTERN = re.compile(r"\bpage\s+\d+\s*/\s*\d+\b", re.IGNORECASE)
# These six private-use glyphs occur only as list markers in the recovered
# corpus. They are normalized to a Markdown-safe bullet, not interpreted.
BULLET_GLYPHS = {"\uf0fc", "\uf0a7", "\uf0b7", "\uf076", "\uf0d8", "\uf02a"}


def clean_text(text: str) -> str:
    """Conservatively normalize text while removing known page header/footer artifacts."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    for glyph in BULLET_GLYPHS:
        text = text.replace(glyph, "-")
    lines = [line.replace("\t", "    ").rstrip() for line in text.split("\n")]
    lines = [line for line in lines if not PAGE_ARTIFACT_PATTERN.search(line)]
    cleaned = "\n".join(lines).strip()
    return re.sub(r"\n{3,}", "\n\n", cleaned)


def preprocess_documents(records: Iterable[SourceDocument]) -> list[SourceDocument]:
    """Apply conservative cleaning while retaining every source metadata field."""
    return [
        SourceDocument(
            document_id=record.document_id,
            source_filename=record.source_filename,
            text=clean_text(record.text),
            section=record.section,
            source_type=record.source_type,
            page_number=record.page_number,
        )
        for record in records
        if clean_text(record.text)
    ]
