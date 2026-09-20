"""Test isolation: mock LLM + throw-away Qdrant/catalog storage, so tests never touch a running server's index."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_TMP = Path(os.environ.get("PYTEST_STORAGE", ROOT / "storage" / "_pytest"))

os.environ.update({
    "LLM_PROVIDER": "mock",
    "QDRANT_URL": "",
    "QDRANT_PATH": str(_TMP / "qdrant"),
    "QDRANT_COLLECTION": "pytest_intranet",
    "CATALOG_PATH": str(_TMP / "catalog.json"),
    "SHEETS_DB_PATH": str(_TMP / "sheets.db"),
})
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def indexed():
    """Generate the synthetic pack if needed and ingest it into the isolated test collection."""
    data = ROOT / "data" / "intranet"
    if not (data / "manifest.json").exists() or not (data / "operations.db").exists():
        subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_data.py")], check=True)
    from src.ingestion.ingest import ingest_all

    report = ingest_all(force=True, recreate=True)
    assert not report["errors"], report["errors"]
    return report
