"""Load Markdown, PDF, and DOCX files into ordered source records."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Iterable

import pymupdf as fitz
from docx import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

from .models import SourceDocument, SourceType

SUPPORTED_SUFFIXES = {".md": "markdown", ".pdf": "pdf", ".docx": "docx"}


class DocumentLoadError(ValueError):
    """Raised when a document cannot safely be read by this pipeline."""


def detect_source_type(path: str | Path) -> SourceType:
    """Return the supported source type inferred from a file suffix."""
    suffix = Path(path).suffix.lower()
    try:
        return SUPPORTED_SUFFIXES[suffix]  # type: ignore[return-value]
    except KeyError as error:
        raise DocumentLoadError(f"Unsupported document format: {suffix or 'no extension'}") from error


def make_document_id(path: str | Path) -> str:
    """Create a stable ID from the original filename, not its local directory."""
    filename = Path(path).name
    safe_name = re.sub(r"[^a-z0-9]+", "-", Path(filename).stem.casefold()).strip("-")
    digest = hashlib.sha256(filename.encode("utf-8")).hexdigest()[:10]
    return f"{safe_name}-{digest}"


def load_document(path: str | Path) -> list[SourceDocument]:
    """Load one supported readable file, preserving its original source metadata."""
    source_path = Path(path)
    if not source_path.is_file():
        raise DocumentLoadError(f"Document is missing or unreadable: {source_path}")
    source_type = detect_source_type(source_path)
    document_id = make_document_id(source_path)
    try:
        if source_type == "markdown":
            return _load_markdown(source_path, document_id)
        if source_type == "pdf":
            return _load_pdf(source_path, document_id)
        return _load_docx(source_path, document_id)
    except DocumentLoadError:
        raise
    except Exception as error:  # library errors differ by corrupt-file format
        raise DocumentLoadError(f"Could not read {source_path.name}: {error}") from error


def load_documents(paths: Iterable[str | Path]) -> list[SourceDocument]:
    """Load multiple documents in the order supplied by the caller."""
    records: list[SourceDocument] = []
    for path in paths:
        records.extend(load_document(path))
    return records


def _record(path: Path, document_id: str, text: str, source_type: SourceType,
            section: str | None = None, page_number: int | None = None) -> SourceDocument:
    return SourceDocument(document_id, path.name, text, section, source_type, page_number)


def _load_markdown(path: Path, document_id: str) -> list[SourceDocument]:
    text = path.read_text(encoding="utf-8-sig")
    if not text.strip():
        raise DocumentLoadError(f"Document has no extractable text: {path.name}")
    # Keep headings in their text. Article entries with dotted leaders belong to
    # a table of contents, so they are deliberately not treated as sections.
    matches = list(_markdown_section_matches(text))
    if not matches:
        return [_record(path, document_id, text, "markdown")]
    records: list[SourceDocument] = []
    prefix = text[:matches[0].start()]
    if prefix.strip():
        records.append(_record(path, document_id, prefix, "markdown"))
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        section_text = text[match.start():end]
        if section_text.strip():
            records.append(_record(path, document_id, section_text, "markdown", match.group("section")))
    return records


def _markdown_section_matches(text: str) -> Iterable[re.Match[str]]:
    """Find reliable ATX, Roman-numbered, and Article Markdown section lines."""
    pattern = re.compile(
        r"(?m)^(?:"
        r"#{1,6}\s+(?P<atx>.+?)\s*#*"
        r"|(?P<article>[Aa]rticle\s+\d+\s*(?::[^\n]*)?)"
        r"|(?P<roman>[IVXLCDM]+\.\s+[^\n]+)"
        r")\s*$",
    )
    for match in pattern.finditer(text):
        line = match.group(0).strip()
        if re.search(r"\.{3,}", line):
            continue
        section = next(value for value in match.group("atx", "article", "roman") if value is not None)
        # A named group makes the extraction call-site independent of syntax.
        yield _SectionMatch(match, section.strip())


class _SectionMatch:
    """Small match adapter exposing offsets plus a normalized section value."""

    def __init__(self, match: re.Match[str], section: str) -> None:
        self._match = match
        self._section = section

    def start(self) -> int:
        return self._match.start()

    def group(self, name: str) -> str:
        if name != "section":
            raise IndexError(name)
        return self._section


def _load_pdf(path: Path, document_id: str) -> list[SourceDocument]:
    records: list[SourceDocument] = []
    with fitz.open(path) as pdf:
        for index, page in enumerate(pdf):
            text = page.get_text("text")
            if text.strip():
                records.append(_record(path, document_id, text, "pdf", page_number=index + 1))
    if not records:
        raise DocumentLoadError(f"Document has no extractable text: {path.name}")
    return records


def _iter_docx_blocks(document: DocxDocument) -> Iterable[Paragraph | Table]:
    """Yield paragraphs and tables in their XML order, not grouped by type."""
    for child in document.element.body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, document)
        elif isinstance(child, CT_Tbl):
            yield Table(child, document)


def _table_text(table: Table) -> str:
    rows = []
    for row in table.rows:
        cells = [" ".join(cell.text.split()) for cell in row.cells]
        if any(cells):
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def _load_docx(path: Path, document_id: str) -> list[SourceDocument]:
    document = DocxDocument(path)
    records: list[SourceDocument] = []
    current_section: str | None = None
    for block in _iter_docx_blocks(document):
        if isinstance(block, Paragraph):
            text = block.text
            if not text.strip():
                continue
            if block.style and block.style.name.startswith("Heading"):
                current_section = text.strip()
            records.append(_record(path, document_id, text, "docx", current_section))
        else:
            text = _table_text(block)
            if text.strip():
                records.append(_record(path, document_id, text, "docx", current_section))
    if not records:
        raise DocumentLoadError(f"Document has no extractable text: {path.name}")
    return records
