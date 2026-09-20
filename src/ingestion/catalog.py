"""Structured-data catalog: SQLite tables + Excel sheets exposed to the sandboxed SQL / Python tools.

Excel sheets are materialised into `storage/sheets.db` so they can be queried with read-only SQL as well as
loaded into pandas. Every table carries `allowed_roles`, so the calculation agent enforces the same RBAC as
the retriever.
"""
from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

from src.citations import sheet_citation, sql_citation
from src.config import get_settings

MAX_CATEGORICAL = 25


def slug(name: str) -> str:
    s = re.sub(r"[^0-9a-zA-Z]+", "_", name).strip("_").lower()
    return s if s and not s[0].isdigit() else f"t_{s}"


def ro_uri(path: Path) -> str:
    return path.resolve().as_uri() + "?mode=ro"


def _introspect(con: sqlite3.Connection, table: str) -> tuple[list[dict], int]:
    cols = []
    for _cid, name, ctype, *_ in con.execute(f'PRAGMA table_info("{table}")'):
        col = {"name": name, "type": (ctype or "").upper() or "TEXT"}
        if "CHAR" in col["type"] or "TEXT" in col["type"] or col["type"] == "":
            vals = [r[0] for r in con.execute(
                f'SELECT DISTINCT "{name}" FROM "{table}" WHERE "{name}" IS NOT NULL LIMIT {MAX_CATEGORICAL + 1}')]
            if len(vals) <= MAX_CATEGORICAL:
                col["values"] = [str(v) for v in vals]
        cols.append(col)
    n = con.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
    return cols, n


def load_catalog() -> dict:
    p = get_settings().path(get_settings().catalog_path)
    if p.exists():
        return json.loads(p.read_text("utf-8"))
    return {"databases": {}, "tables": {}}


def save_catalog(cat: dict) -> None:
    p = get_settings().path(get_settings().catalog_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cat, indent=2), "utf-8")


def register_sqlite(cat: dict, db_file: Path, meta: dict) -> list[str]:
    """Register tables of a SQLite file listed in the manifest. Returns table names."""
    alias = slug(db_file.stem)
    cat["databases"][alias] = str(db_file.resolve())
    con = sqlite3.connect(ro_uri(db_file), uri=True)
    try:
        wanted = meta.get("tables") or {
            r[0]: "" for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}
        names = []
        for table, desc in wanted.items():
            cols, n = _introspect(con, table)
            cat["tables"][table] = {
                "name": table, "kind": "sqlite", "db_alias": alias, "source_file": db_file.name,
                "citation": sql_citation(table), "allowed_roles": list(meta["allowed_roles"]),
                "description": desc, "columns": cols, "row_count": n,
            }
            names.append(table)
        return names
    finally:
        con.close()


def register_xlsx(cat: dict, xlsx: Path, frames: dict, allowed_roles: list[str]) -> list[str]:
    """Write each sheet into sheets.db and register it. Returns table names."""
    s = get_settings()
    sheets_db = s.path(s.sheets_db_path)
    sheets_db.parent.mkdir(parents=True, exist_ok=True)
    cat["databases"]["sheets"] = str(sheets_db.resolve())
    unregister_source(cat, xlsx.name)
    con = sqlite3.connect(sheets_db)
    names = []
    try:
        for sheet, df in frames.items():
            table = slug(sheet)
            owner = cat["tables"].get(table)
            if owner and owner["source_file"] != xlsx.name:
                table = f"{slug(xlsx.stem)}__{table}"
            out = df.copy()
            out.columns = [slug(c) for c in out.columns]
            out.to_sql(table, con, if_exists="replace", index=False)
            cols, n = _introspect(con, table)
            cat["tables"][table] = {
                "name": table, "kind": "xlsx", "db_alias": "sheets", "source_file": xlsx.name, "sheet_name": sheet,
                "citation": sheet_citation(xlsx.name, sheet), "allowed_roles": list(allowed_roles),
                "description": f"Sheet '{sheet}' of workbook {xlsx.name}", "columns": cols, "row_count": n,
            }
            names.append(table)
        con.commit()
    finally:
        con.close()
    return names


def unregister_source(cat: dict, source_file: str) -> None:
    gone = [t for t, m in cat["tables"].items() if m["source_file"] == source_file]
    if not gone:
        return
    sheets_db = cat["databases"].get("sheets")
    if sheets_db and Path(sheets_db).exists():
        con = sqlite3.connect(sheets_db)
        for t in gone:
            if cat["tables"][t]["kind"] == "xlsx":
                con.execute(f'DROP TABLE IF EXISTS "{t}"')
        con.commit()
        con.close()
    for t in gone:
        cat["tables"].pop(t, None)
