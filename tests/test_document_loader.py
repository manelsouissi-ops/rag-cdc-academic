from pathlib import Path

import pymupdf as fitz
import pytest
from docx import Document

from src.document_loader import DocumentLoadError, load_document


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("filename", ["CCAP_Tataouine.md", "CPTP_Tataouine.md", "TdR_Ketchi.md"])
def test_recovered_markdown_documents_load_with_original_metadata(filename: str):
    records = load_document(ROOT / "data" / "documents" / filename)
    assert records
    assert all(record.source_filename == filename for record in records)
    assert all(record.source_type == "markdown" for record in records)
    assert all(record.page_number is None for record in records)
    assert "".join(record.text for record in records).strip()


def test_markdown_headings_and_unicode_are_preserved(tmp_path: Path):
    source = tmp_path / "étude.md"
    source.write_text("# Étude hydraulique\n\nDébit : 12,5 m³/h.", encoding="utf-8")
    records = load_document(source)
    assert records[0].section == "Étude hydraulique"
    assert "# Étude hydraulique" in records[0].text
    assert "12,5 m³/h" in records[0].text


def test_numbered_markdown_sections_exclude_dotted_contents_entries(tmp_path: Path):
    source = tmp_path / "sections.md"
    source.write_text(
        "ARTICLE 1: OBJET ................................ 3\n\n"
        "Article 1: Objet réel\n\nExigence A.\n\n"
        "II. DONNÉES\n\nExigence B.",
        encoding="utf-8",
    )
    records = load_document(source)
    assert [record.section for record in records] == [None, "Article 1: Objet réel", "II. DONNÉES"]
    assert "ARTICLE 1: OBJET" in records[0].text
    assert "Exigence A." in records[1].text


def test_pdf_is_extracted_by_verified_page(tmp_path: Path):
    source = tmp_path / "fixture.pdf"
    pdf = fitz.open()
    for text in ("Page un – données", "Page deux – exigences"):
        page = pdf.new_page()
        page.insert_text((72, 72), text)
    pdf.save(source)
    records = load_document(source)
    assert [record.page_number for record in records] == [1, 2]
    assert [record.text.strip() for record in records] == ["Page un · données", "Page deux · exigences"]


def test_docx_paragraphs_and_tables_stay_in_document_order(tmp_path: Path):
    source = tmp_path / "fixture.docx"
    document = Document()
    document.add_heading("Exigences", level=1)
    document.add_paragraph("Premier paragraphe avec électricité.")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Débit"
    table.cell(0, 1).text = "12,5 m³/h"
    document.add_paragraph("Dernier paragraphe.")
    document.save(source)
    records = load_document(source)
    texts = [record.text for record in records]
    assert texts[0] == "Exigences"
    assert texts[1] == "Premier paragraphe avec électricité."
    assert texts[2] == "Débit | 12,5 m³/h"
    assert texts[3] == "Dernier paragraphe."
    assert all(record.section == "Exigences" for record in records)


def test_unsupported_and_empty_documents_fail_gracefully(tmp_path: Path):
    unknown = tmp_path / "source.txt"
    unknown.write_text("text", encoding="utf-8")
    empty = tmp_path / "empty.md"
    empty.write_text("\n", encoding="utf-8")
    with pytest.raises(DocumentLoadError, match="Unsupported"):
        load_document(unknown)
    with pytest.raises(DocumentLoadError, match="no extractable"):
        load_document(empty)
