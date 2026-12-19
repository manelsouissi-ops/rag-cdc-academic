"""Data contracts shared by loading, cleaning, and chunking."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal


SourceType = Literal["markdown", "pdf", "docx"]


@dataclass(frozen=True)
class SourceDocument:
    """One extracted, ordered portion of a source document."""

    document_id: str
    source_filename: str
    text: str
    section: str | None
    source_type: SourceType
    page_number: int | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class Chunk:
    """A retrieval-ready text chunk; no embeddings or index data are included."""

    chunk_id: str
    document_id: str
    source_filename: str
    text: str
    position: int
    # An empty tuple means the recovered source had no reliable section marker.
    # Multiple entries are retained when a chunk crosses verified sections.
    section: tuple[str, ...]
    page_start: int | None
    page_end: int | None
    token_count: int
    source_type: SourceType

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
