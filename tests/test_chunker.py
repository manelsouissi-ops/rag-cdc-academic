from src.chunker import chunk_documents
from src.models import SourceDocument


def _record(document_id: str, text: str, section: str = "Section") -> SourceDocument:
    return SourceDocument(document_id, f"{document_id}.md", text, section, "markdown")


def test_chunking_is_deterministic_and_never_crosses_documents():
    records = [_record("alpha", "alpha " * 120), _record("beta", "beta " * 120)]
    first = chunk_documents(records, target_tokens=70, overlap_tokens=10)
    second = chunk_documents(records, target_tokens=70, overlap_tokens=10)
    assert first == second
    assert {chunk.document_id for chunk in first} == {"alpha", "beta"}
    assert all(not ("alpha" in chunk.text and "beta" in chunk.text) for chunk in first)


def test_chunking_retains_text_and_applies_overlap():
    first_paragraph = " ".join(f"a{i}" for i in range(45))
    second_paragraph = " ".join(f"b{i}" for i in range(45))
    third_paragraph = " ".join(f"c{i}" for i in range(45))
    source = "\n\n".join([first_paragraph, second_paragraph, third_paragraph])
    chunks = chunk_documents([_record("coverage", source)], target_tokens=90, overlap_tokens=15)
    combined = " ".join(chunk.text for chunk in chunks)
    assert all(word in combined for word in source.split())
    assert len(chunks) >= 2
    assert set(chunks[0].text.split()[-15:]).issubset(set(chunks[1].text.split()))
    assert all(chunk.source_type == "markdown" and chunk.page_start is None for chunk in chunks)


def test_chunk_ids_include_positions_and_source_metadata():
    chunks = chunk_documents([_record("named", "une phrase utile")])
    assert chunks[0].chunk_id.startswith("named-chunk-0000-")
    assert chunks[0].source_filename == "named.md"
    assert chunks[0].section == ("Section",)


def test_multi_section_chunk_retains_every_verified_section_and_heading_content():
    records = [
        _record("multi", "# I. PREMIÈRE\n\nExigence hydraulique.", "I. PREMIÈRE"),
        _record("multi", "# II. DEUXIÈME\n\nExigence électrique.", "II. DEUXIÈME"),
    ]
    chunks = chunk_documents(records, target_tokens=100, overlap_tokens=10)
    assert len(chunks) == 1
    assert chunks[0].section == ("I. PREMIÈRE", "II. DEUXIÈME")
    assert "I. PREMIÈRE" in chunks[0].text
    assert "Exigence hydraulique" in chunks[0].text
    assert chunks[0].page_start is None and chunks[0].page_end is None


def test_smaller_overlap_keeps_complete_content_and_reduces_repeated_tokens():
    source = "\n\n".join(" ".join(f"p{part}_{word}" for word in range(55)) for part in range(4))
    record = _record("overlap", source)
    chunks_90 = chunk_documents([record], target_tokens=150, overlap_tokens=90)
    chunks_50 = chunk_documents([record], target_tokens=150, overlap_tokens=50)
    source_tokens = len(source.split())
    assert all(word in " ".join(chunk.text for chunk in chunks_50) for word in source.split())
    assert sum(chunk.token_count for chunk in chunks_50) - source_tokens < sum(chunk.token_count for chunk in chunks_90) - source_tokens
    assert chunk_documents([record], target_tokens=150, overlap_tokens=50) == chunks_50
