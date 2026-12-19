from src.models import SourceDocument
from src.preprocessing import clean_text, preprocess_documents


def test_clean_text_preserves_markdown_unicode_values_and_paragraphs():
    raw = "\r\n# Étude\t\r\n\r\nDébit\u00a0: 12,5 m³/h.   \r\n\r\n\r\nDate : 03/06/2026\r\n"
    cleaned = clean_text(raw)
    assert cleaned == "# Étude\n\nDébit : 12,5 m³/h.\n\nDate : 03/06/2026"


def test_preprocessing_keeps_source_metadata():
    record = SourceDocument("doc", "source.md", "  Bonjour électricité.  ", "Titre", "markdown")
    cleaned = preprocess_documents([record])
    assert cleaned[0].text == "Bonjour électricité."
    assert cleaned[0].document_id == "doc"
    assert cleaned[0].section == "Titre"
    assert cleaned[0].page_number is None


def test_known_list_glyphs_are_normalized_and_page_artifacts_are_not_semantic_text():
    raw = "En-tête Page 3 / 6\n\uf0a7 Débit : 12,5 m³/h\n\uf0fc Réservoir tampon"
    cleaned = clean_text(raw)
    assert "Page 3 / 6" not in cleaned
    assert cleaned == "- Débit : 12,5 m³/h\n- Réservoir tampon"
