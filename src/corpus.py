"""Explicit corpus selection; validation samples are never indexed by default."""

from __future__ import annotations

import json
from pathlib import Path


def load_active_document_paths(project_root: str | Path) -> list[Path]:
    """Return manifest-selected active documents in declared, reproducible order."""
    root = Path(project_root)
    manifest_path = root / "data" / "corpus_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    documents_dir = root / "data" / "documents"
    paths = [documents_dir / filename for filename in manifest["active_documents"]]
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Active corpus document(s) missing: {', '.join(missing)}")
    return paths
