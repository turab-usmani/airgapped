"""Idempotent ingestion: parse -> chunk -> embed (dense + BM25) -> upsert into Qdrant, plus structured catalog.

CLI:
    python -m src.ingestion.ingest            # incremental (skips unchanged files by SHA-256)
    python -m src.ingestion.ingest --force    # re-embed everything
    python -m src.ingestion.ingest --recreate # drop and rebuild the collection
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import threading
import time
from pathlib import Path

from src.config import TIERS, get_settings
from src.ingestion import catalog as cat_mod
from src.ingestion import indexer
from src.ingestion.chunker import chunk_blocks
from src.ingestion.parsers import SUPPORTED_EXTS, parse_file, read_xlsx_sheets

log = logging.getLogger("ingest")
INGEST_LOCK = threading.Lock()
# Bump when parsing/chunking logic changes so incremental runs re-index affected files.
PIPELINE_VERSION = "2"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_manifest() -> dict:
    p = get_settings().manifest_path
    m = json.loads(p.read_text("utf-8")) if p.exists() else {}
    m.setdefault("documents", {})
    m.setdefault("databases", {})
    return m


def save_manifest(m: dict) -> None:
    get_settings().manifest_path.write_text(json.dumps(m, indent=2), "utf-8")


def validate_roles(roles: list[str]) -> list[str]:
    clean = sorted({r.strip().lower() for r in roles if r and r.strip()})
    bad = [r for r in clean if r not in TIERS]
    if bad or not clean:
        raise ValueError(f"allowed_roles must be a non-empty subset of {list(TIERS)}; got {roles}")
    return clean


def doc_path(name: str, meta: dict) -> Path:
    s = get_settings()
    return s.data_path / meta.get("path", name)


def ingest_document(path: Path, allowed_roles: list[str], title: str = "", *, force: bool = False,
                    catalog: dict | None = None) -> dict:
    s = get_settings()
    allowed_roles = validate_roles(allowed_roles)
    file_hash = sha256(path)
    # the hash also covers the ACL and pipeline version, so re-tagging a file or changing the chunker re-indexes it
    acl_hash = hashlib.sha256(f"{file_hash}|{','.join(allowed_roles)}|{PIPELINE_VERSION}|{s.chunk_tokens}".encode()).hexdigest()
    t0 = time.perf_counter()

    if path.suffix.lower() == ".xlsx" and catalog is not None:
        cat_mod.register_xlsx(catalog, path, read_xlsx_sheets(path), allowed_roles)

    if not force and indexer.indexed_hash(path.name) == acl_hash:
        return {"file": path.name, "status": "unchanged", "chunks": 0, "allowed_roles": allowed_roles}

    blocks = parse_file(path)
    chunks = chunk_blocks(blocks, source_file=path.name, allowed_roles=allowed_roles, doc_title=title,
                          chunk_tokens=s.chunk_tokens, overlap_tokens=s.chunk_overlap_tokens)
    indexer.delete_source(path.name)
    n = indexer.upsert_chunks(chunks, acl_hash)
    return {"file": path.name, "status": "indexed", "chunks": n, "allowed_roles": allowed_roles,
            "seconds": round(time.perf_counter() - t0, 2)}


def ingest_all(*, force: bool = False, recreate: bool = False, prune: bool = True) -> dict:
    with INGEST_LOCK:
        t0 = time.perf_counter()
        s = get_settings()
        indexer.ensure_collection(recreate=recreate)
        manifest = load_manifest()
        catalog = {"databases": {}, "tables": {}}
        results, errors = [], []

        for name, meta in manifest["documents"].items():
            path = doc_path(name, meta)
            if not path.exists() or path.suffix.lower() not in SUPPORTED_EXTS:
                errors.append({"file": name, "error": "missing or unsupported file"})
                continue
            try:
                results.append(ingest_document(path, meta["allowed_roles"], meta.get("title", ""), force=force,
                                               catalog=catalog))
            except Exception as exc:  # keep going; report per-file failures
                log.exception("failed to ingest %s", name)
                errors.append({"file": name, "error": str(exc)})

        for db_name, meta in manifest["databases"].items():
            db_path = s.data_path / db_name
            if db_path.exists():
                try:
                    meta = {**meta, "allowed_roles": validate_roles(meta["allowed_roles"])}
                    tables = cat_mod.register_sqlite(catalog, db_path, meta)
                    results.append({"file": db_name, "status": "cataloged", "tables": tables,
                                    "allowed_roles": meta["allowed_roles"]})
                except Exception as exc:
                    errors.append({"file": db_name, "error": str(exc)})
            else:
                errors.append({"file": db_name, "error": "missing database"})

        untagged = sorted(p.name for p in s.data_path.iterdir()
                          if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS and p.name not in manifest["documents"])
        pruned = []
        if prune:
            for src in indexer.indexed_sources():
                if src not in manifest["documents"]:
                    indexer.delete_source(src)
                    pruned.append(src)

        cat_mod.save_catalog(catalog)
        return {
            "results": results, "errors": errors, "pruned": pruned,
            "untagged_skipped": untagged, "total_chunks": indexer.count(),
            "tables": sorted(catalog["tables"]), "seconds": round(time.perf_counter() - t0, 2),
        }


def ingest_upload(path: Path, allowed_roles: list[str], title: str = "") -> dict:
    """Register an uploaded file in the manifest and index it (plus refresh the catalog)."""
    s = get_settings()
    allowed_roles = validate_roles(allowed_roles)
    manifest = load_manifest()
    rel = path.resolve().relative_to(s.data_path.resolve()).as_posix()
    manifest["documents"][path.name] = {"allowed_roles": allowed_roles, "title": title or path.stem, "path": rel}
    save_manifest(manifest)
    return ingest_all(force=False)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Ingest the intranet pack into Qdrant")
    ap.add_argument("--force", action="store_true", help="re-embed every document")
    ap.add_argument("--recreate", action="store_true", help="drop and recreate the collection")
    ap.add_argument("--no-prune", action="store_true", help="keep chunks of documents no longer in the manifest")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    report = ingest_all(force=args.force, recreate=args.recreate, prune=not args.no_prune)
    for r in report["results"]:
        extra = f"{r.get('chunks', 0):>3} chunks" if "chunks" in r else f"tables: {', '.join(r['tables'])}"
        print(f"  {r['status']:<10} {r['file']:<28} {extra:<36} roles={r['allowed_roles']}")
    for e in report["errors"]:
        print(f"  ERROR      {e['file']}: {e['error']}")
    if report["untagged_skipped"]:
        print(f"  skipped (no access tag in manifest): {report['untagged_skipped']}")
    print(f"Total chunks in collection: {report['total_chunks']}  |  SQL tables: {report['tables']}  "
          f"|  {report['seconds']}s")
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
