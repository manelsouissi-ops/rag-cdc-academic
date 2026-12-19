"""Structure-aware, approximate-token chunking for local source records."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from collections.abc import Iterable

from .models import Chunk, SourceDocument

TOKEN_PATTERN = re.compile(r"\S+")


def approximate_token_count(text: str) -> int:
    """Count whitespace-delimited tokens; this is an explicit approximation."""
    return len(TOKEN_PATTERN.findall(text))


def _split_long_unit(text: str, limit: int) -> list[str]:
    words = text.split()
    return [" ".join(words[start:start + limit]) for start in range(0, len(words), limit)]


def _units(record: SourceDocument, maximum_tokens: int) -> list[str]:
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", record.text) if part.strip()]
    # Keep a section title with its first substantive paragraph whenever possible.
    if record.section and len(paragraphs) > 1 and record.section.casefold() in paragraphs[0].casefold():
        paragraphs[1] = f"{paragraphs[0]}\n\n{paragraphs[1]}"
        paragraphs.pop(0)
    output: list[str] = []
    for paragraph in paragraphs:
        if approximate_token_count(paragraph) <= maximum_tokens:
            output.append(paragraph)
        else:  # only split a paragraph when it cannot fit in a target-sized chunk
            output.extend(_split_long_unit(paragraph, maximum_tokens))
    return output


def _tail_overlap(
    pieces: list[tuple[str, SourceDocument, tuple[str, ...]]], overlap_tokens: int
) -> tuple[str, tuple[str, ...]]:
    words = [(word, sections) for text, _, sections in pieces for word in text.split()]
    tail = words[-overlap_tokens:] if overlap_tokens else []
    sections = tuple(dict.fromkeys(section for _, section_list in tail for section in section_list))
    return " ".join(word for word, _ in tail), sections


def chunk_documents(records: Iterable[SourceDocument], target_tokens: int = 600,
                    overlap_tokens: int = 90) -> list[Chunk]:
    """Chunk each document independently, preferring paragraph boundaries.

    Token counts use whitespace-delimited tokens, an intentionally simple and
    documented approximation rather than a model-specific tokenizer.
    """
    if target_tokens <= 0 or overlap_tokens < 0 or overlap_tokens >= target_tokens:
        raise ValueError("target_tokens must be positive and overlap smaller than target")
    grouped: dict[str, list[SourceDocument]] = defaultdict(list)
    for record in records:
        grouped[record.document_id].append(record)
    chunks: list[Chunk] = []
    for document_records in grouped.values():
        position = 0
        buffer: list[tuple[str, SourceDocument, tuple[str, ...]]] = []
        overlap = ""
        overlap_sections: tuple[str, ...] = ()

        def emit() -> None:
            nonlocal position, buffer, overlap, overlap_sections
            if not buffer:
                return
            text = "\n\n".join(piece for piece, _, _ in buffer)
            first = buffer[0][1]
            page_numbers = [record.page_number for _, record, _ in buffer if record.page_number is not None]
            sections = tuple(dict.fromkeys(section for _, _, section_list in buffer for section in section_list))
            signature = f"{first.document_id}:{position}:{text}".encode("utf-8")
            chunk_id = f"{first.document_id}-chunk-{position:04d}-{hashlib.sha256(signature).hexdigest()[:10]}"
            chunks.append(Chunk(
                chunk_id=chunk_id, document_id=first.document_id,
                source_filename=first.source_filename, text=text, position=position,
                section=sections,
                page_start=min(page_numbers) if page_numbers else None,
                page_end=max(page_numbers) if page_numbers else None,
                token_count=approximate_token_count(text), source_type=first.source_type,
            ))
            position += 1
            overlap, overlap_sections = _tail_overlap(buffer, overlap_tokens)
            buffer = []

        for record in document_records:
            for unit in _units(record, target_tokens):
                candidate = "\n\n".join([piece for piece, _, _ in buffer] + [unit])
                if buffer and approximate_token_count(candidate) > target_tokens:
                    emit()
                if not buffer and overlap:
                    # Include overlap only when it still leaves a useful chunk.
                    candidate_with_overlap = f"{overlap}\n\n{unit}"
                    if approximate_token_count(candidate_with_overlap) <= target_tokens:
                        overlap_record = SourceDocument(
                            document_id=record.document_id, source_filename=record.source_filename,
                            text=overlap, section=None, source_type=record.source_type,
                            page_number=record.page_number,
                        )
                        buffer.append((overlap, overlap_record, overlap_sections))
                buffer.append((unit, record, (record.section,) if record.section else ()))
        emit()
    return chunks
