"""Citation formatting, parsing and validation.

Canonical inline formats:
    [filename, p. X]          PDF / DOCX page
    [filename, Sheet: Y]      Excel sheet
    [SQLite: table_name]      structured database table
"""
from __future__ import annotations

import re

CONTEXT_LABEL_RE = re.compile(r"\s*\[(?:S|T)\d{1,2}\]")
CITE_RE = re.compile(r"\[([^\[\]\n]{3,160})\]")
_PAGE_RE = re.compile(r"^(?P<file>[^,\]]+?\.\w{2,5})\s*,\s*(?:p\.?|pp\.?|page)\s*(?P<page>\d+)\s*$", re.I)
_SHEET_RE = re.compile(r"^(?P<file>[^,\]]+?\.xlsx?)\s*,\s*(?:sheet|tab)\s*[:=]?\s*(?P<sheet>[^\]]+?)\s*$", re.I)
_SQL_RE = re.compile(r"^(?:sqlite|sql|db|table)\s*[:=]\s*(?P<table>[A-Za-z_][\w.]*)\s*$", re.I)


def page_citation(source_file: str, page: int | None) -> str:
    return f"[{source_file}, p. {page or 1}]"


def sheet_citation(source_file: str, sheet: str) -> str:
    return f"[{source_file}, Sheet: {sheet}]"


def sql_citation(table: str) -> str:
    return f"[SQLite: {table}]"


def normalize(inner: str) -> str | None:
    """Normalise one citation body (without brackets) into canonical form, or None if not a citation."""
    s = inner.strip().strip("`'\" ")
    if m := _SQL_RE.match(s):
        return sql_citation(m["table"])
    if m := _SHEET_RE.match(s):
        return sheet_citation(m["file"].strip(), m["sheet"].strip())
    if m := _PAGE_RE.match(s):
        return page_citation(m["file"].strip(), int(m["page"]))
    return None


def extract(text: str) -> list[tuple[str, str | None]]:
    """Return [(raw_match_with_brackets, canonical_or_None)] in order of appearance."""
    return [(m.group(0), normalize(m.group(1))) for m in CITE_RE.finditer(text or "")]


def canonical_set(text: str) -> list[str]:
    seen, out = set(), []
    for _raw, canon in extract(text):
        if canon and canon not in seen:
            seen.add(canon)
            out.append(canon)
    return out


def enforce(answer: str, allowed: set[str]) -> tuple[str, list[str], list[str]]:
    """Rewrite citations to canonical form; drop citations that are not in `allowed`.

    Returns (clean_answer, valid_citations_in_order, removed_raw_citations).
    """
    valid: list[str] = []
    removed: list[str] = []

    def _sub(m: re.Match) -> str:
        canon = normalize(m.group(1))
        if canon is None:
            # A multi-citation like "[a.pdf, p. 1; b.pdf, p. 2]"
            parts = [normalize(p) for p in re.split(r";|\]\s*\[", m.group(1))]
            if parts and all(parts):
                kept = [p for p in parts if p in allowed]
                removed.extend(p for p in parts if p not in allowed)
                valid.extend(p for p in kept if p not in valid)
                return " ".join(kept)
            return m.group(0)  # not a citation (e.g. a markdown checkbox) — leave untouched
        if canon in allowed:
            if canon not in valid:
                valid.append(canon)
            return canon
        removed.append(m.group(0))
        return ""

    # The prompt labels context blocks [S1], [T1], ...; small models sometimes echo them as citations.
    clean = CONTEXT_LABEL_RE.sub("", answer or "")
    clean = CITE_RE.sub(_sub, clean)
    clean = re.sub(r"[ \t]+([.,;:])", r"\1", clean)
    clean = re.sub(r"[ \t]{2,}", " ", clean).strip()
    return clean, valid, removed
