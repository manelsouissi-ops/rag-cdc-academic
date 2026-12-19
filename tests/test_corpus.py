import json

import pytest

from src.corpus import load_active_document_paths


def test_active_corpus_manifest_selects_only_declared_documents(tmp_path):
    documents = tmp_path / "data" / "documents"
    documents.mkdir(parents=True)
    (documents / "active.md").write_text("# Active", encoding="utf-8")
    (documents / "sample.docx").write_bytes(b"sample")
    (tmp_path / "data" / "corpus_manifest.json").write_text(
        json.dumps({"active_documents": ["active.md"], "validation_samples": ["sample.docx"]}), encoding="utf-8"
    )
    assert [path.name for path in load_active_document_paths(tmp_path)] == ["active.md"]


def test_active_corpus_manifest_reports_missing_selected_file(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "corpus_manifest.json").write_text(
        json.dumps({"active_documents": ["missing.pdf"]}), encoding="utf-8"
    )
    with pytest.raises(FileNotFoundError, match="missing.pdf"):
        load_active_document_paths(tmp_path)
