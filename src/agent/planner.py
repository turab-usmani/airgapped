"""Catalog-aware planning helpers for the calculation agent.

* `score_tables` maps a question onto structured sources using only catalog *metadata* (table/column names,
  categorical values). It runs over ALL tables so that a question aimed at a source the role cannot read is
  refused explicitly instead of being "answered" from the wrong table.
* `heuristic_sql` is a deterministic NL->SQL planner for single-table aggregate questions. It powers the
  offline mock-LLM mode and is the fallback when the local LLM's SQL fails validation or execution.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.agent.text import STOPWORDS, content_terms, stem, words

MIN_TABLE_SCORE = 3.0
_SKIP_COL_TERMS = {"usd", "id", "pct"}
_ALLOWED_CAPS = re.compile(r"^(Q[1-4]|FY\d{2,4}|USD|SQL|API|Meridian|Systems|I|BOM|HR|IT|CPU|SLA)$")


class PlanError(Exception):
    pass


@dataclass
class TableMatch:
    name: str
    score: float
    matched: list[str] = field(default_factory=list)


def _split(name: str) -> list[str]:
    return [stem(p) for p in re.split(r"[_\W]+", name.lower()) if p and p not in STOPWORDS]


def table_vocab(meta: dict) -> dict[str, float]:
    vocab: dict[str, float] = {}

    def add(term: str, w: float):
        if term and term not in _SKIP_COL_TERMS:
            vocab[term] = max(vocab.get(term, 0.0), w)

    for t in _split(meta["name"]) + _split(meta.get("sheet_name") or ""):
        add(t, 3.0)
    for t in _split(meta["source_file"].rsplit(".", 1)[0]):
        add(t, 1.0)
    for col in meta["columns"]:
        for t in _split(col["name"]):
            add(t, 1.5)
    for t in content_terms(meta.get("description", "")):
        add(t, 0.5)
    return vocab


def matched_values(question: str, meta: dict) -> dict[str, list[str]]:
    """{column: [categorical values mentioned in the question]}"""
    q = question.lower()
    out: dict[str, list[str]] = {}
    for col in meta["columns"]:
        for v in col.get("values", []):
            vl = str(v).lower().strip()
            if len(vl) < 2 or vl in STOPWORDS:
                continue
            if re.search(rf"(?<![\w-]){re.escape(vl)}(?![\w-])", q):
                out.setdefault(col["name"], []).append(str(v))
    # drop a value that is a substring of a longer matched value in the same column
    for c, vals in out.items():
        out[c] = [v for v in vals if not any(v != o and v.lower() in o.lower() for o in vals)]
    return out


def score_tables(question: str, tables: dict[str, dict]) -> list[TableMatch]:
    terms = content_terms(question)
    res = []
    for name, meta in tables.items():
        vocab = table_vocab(meta)
        hits = [t for t in terms if t in vocab]
        score = sum(vocab[t] for t in hits)
        for col, vals in matched_values(question, meta).items():
            score += 2.0 * len(vals)
            hits += [f"{col}={v}" for v in vals]
        res.append(TableMatch(name=name, score=round(score, 2), matched=hits))
    return sorted(res, key=lambda m: -m.score)


def unresolved_entities(question: str, meta: dict) -> list[str]:
    """Capitalised tokens (likely entity filters) that the table cannot resolve -> planner must not guess."""
    vocab = table_vocab(meta)
    value_terms = {stem(w) for col in meta["columns"] for v in col.get("values", []) for w in words(str(v))}
    toks = re.findall(r"\b[A-Z][A-Za-z0-9]+\b", question)
    first = re.match(r"\s*([A-Za-z0-9]+)", question)
    out = []
    for i, tok in enumerate(toks):
        if i == 0 and first and first.group(1) == tok:
            continue
        if _ALLOWED_CAPS.match(tok) or tok.lower() in STOPWORDS:
            continue
        st = stem(tok.lower())
        if st not in vocab and st not in value_terms:
            out.append(tok)
    return out


# ----------------------------------------------------------------------------- heuristic NL -> SQL
_AGG_PATTERNS = [
    ("AVG", r"\b(average|avg|mean)\b"),
    ("MAX", r"\b(maximum|max|highest|largest|biggest|most expensive|longest|greatest|top)\b"),
    ("MIN", r"\b(minimum|lowest|smallest|least|cheapest|shortest|fewest)\b"),
    ("SUM", r"\b(total|sum|combined|overall|altogether|aggregate|how much)\b"),
    ("COUNT", r"\b(how many|number of|count)\b"),
]


def detect_agg(question: str) -> str | None:
    q = question.lower()
    for agg, pat in _AGG_PATTERNS:
        if re.search(pat, q):
            if agg == "SUM" and re.search(r"\bhow many\b", q) and not re.search(r"\b(total|sum)\b", q):
                continue
            return agg
    return None


def _numeric_cols(meta: dict) -> list[dict]:
    return [c for c in meta["columns"]
            if any(t in c["type"] for t in ("INT", "REAL", "NUM", "FLOAT", "DOUBLE", "DEC"))
            and not re.search(r"(^id$|_id$)", c["name"])]


def _label_col(meta: dict) -> str | None:
    for pref in ("name", "item", "department", "title"):
        for c in meta["columns"]:
            if c["name"] == pref:
                return c["name"]
    texts = [c["name"] for c in meta["columns"] if "TEXT" in c["type"] and not c["name"].endswith("_id")]
    return texts[0] if texts else None


def _q(ident: str) -> str:
    return '"' + ident.replace('"', '""') + '"'


def _lit(v: str) -> str:
    return "'" + str(v).replace("'", "''") + "'"


def heuristic_sql(question: str, meta: dict) -> tuple[str, str]:
    """Return (sql, explanation) or raise PlanError."""
    if bad := unresolved_entities(question, meta):
        raise PlanError(f"cannot resolve {bad} against table {meta['name']}")
    table = meta["name"]
    q = question.lower()
    agg = detect_agg(question)
    filters = matched_values(question, meta)
    consumed = {stem(w) for vals in filters.values() for v in vals for w in words(v)}
    q_terms = [t for t in content_terms(question) if t not in consumed and t not in set(_split(table))]

    where = []
    for col, vals in filters.items():
        where.append(f"{_q(col)} = {_lit(vals[0])}" if len(vals) == 1
                     else f"{_q(col)} IN ({', '.join(_lit(v) for v in vals)})")
    cols = {c["name"] for c in meta["columns"]}
    if re.search(r"\b(over|exceed\w*|above)\s+(the\s+|its\s+|their\s+)?budget", q):
        spend = next((c for c in cols if "spent" in c or "spend" in c), None)
        budget = next((c for c in cols if "budget" in c), None)
        if spend and budget:
            where.append(f"{_q(spend)} > {_q(budget)}")
            consumed |= {"budget", "spend"}
            q_terms = [t for t in q_terms if t not in {"budget", "spend", "over", "exceed"}]

    # measure column = numeric column with the best term overlap
    best, best_key = None, (0, 0.0)
    for c in _numeric_cols(meta):
        toks = [t for t in _split(c["name"]) if t not in _SKIP_COL_TERMS]
        hit = sum(1 for t in toks if t in q_terms)
        key = (hit, hit / max(len(toks), 1))
        if hit and key > best_key:
            best, best_key = c["name"], key
    if best and agg in (None, "MAX", "MIN") and "remaining" in [*_split(best)] and "remaining" not in q:
        best = None

    group = None
    if m := re.search(r"\b(?:by|per|for each|each)\s+([a-z_]+)", q):
        target = stem(m.group(1))
        group = next((c["name"] for c in meta["columns"] if target in _split(c["name"]) and "values" in c), None)

    w = f" WHERE {' AND '.join(where)}" if where else ""
    label = _label_col(meta)
    if agg == "COUNT":
        # "how many units/minutes ..." sums a measure; "how many incidents ..." counts rows
        nxt = re.search(r"\b(?:how many|number of)\s+([a-z]+)", q)
        if best and nxt and stem(nxt.group(1)) in _split(best):
            agg = "SUM"
    if agg == "COUNT":
        sel = "COUNT(*) AS row_count"
        expl = "count rows"
    elif agg in ("SUM", "AVG"):
        if not best:
            raise PlanError("no numeric column matches the question")
        fn = agg
        sel = f"ROUND({fn}({_q(best)}), 2) AS {fn.lower()}_{best}"
        expl = f"{fn} of {best}"
    elif agg in ("MAX", "MIN"):
        if not best:
            raise PlanError("no numeric column matches the question")
        if label and re.search(r"\b(which|what|who)\b\s+(\w+\s+){0,2}(has|had|have|is|was|with|spent|cost)", q):
            order = "DESC" if agg == "MAX" else "ASC"
            sql = (f"SELECT {_q(label)}, {_q(best)} FROM {_q(table)}{w} "
                   f"ORDER BY {_q(best)} {order} LIMIT 1")
            return sql, f"row with {agg} {best}"
        sel = f"{agg}({_q(best)}) AS {agg.lower()}_{best}"
        expl = f"{agg} of {best}"
    else:
        if not best:
            raise PlanError("no numeric column matches the question")
        lc = [label] if label and label != best else []
        sql = f"SELECT {', '.join(_q(c) for c in lc + [best])} FROM {_q(table)}{w} LIMIT 50"
        return sql, f"lookup {best}"
    if group:
        sql = f"SELECT {_q(group)}, {sel} FROM {_q(table)}{w} GROUP BY {_q(group)} ORDER BY {_q(group)}"
    else:
        sql = f"SELECT {sel} FROM {_q(table)}{w}"
    return sql, expl


# ----------------------------------------------------------------------------- pure arithmetic
_ARITH_CHARS = re.compile(r"^[\d\s.,+\-*/()%x×^]+$")


def arithmetic_expr(question: str) -> str | None:
    """Extract a pure arithmetic expression ("what is 12 * 9800 + 15%?") into Python, else None."""
    q = question.lower()
    q = re.sub(r"(\d+(?:\.\d+)?)\s*%\s*of\s*(\d[\d,]*(?:\.\d+)?)", r"(\1/100*\2)", q)
    q = (q.replace("plus", "+").replace("minus", "-").replace("times", "*").replace("multiplied by", "*")
         .replace("divided by", "/").replace("×", "*").replace("^", "**"))
    m = re.search(r"(?:calculate|compute|what is|what's|evaluate)\s+(.+?)\??$", q)
    expr = (m.group(1) if m else q).strip().rstrip("?.")
    expr = re.sub(r"(?<=\d),(?=\d{3}\b)", "", expr)
    expr = re.sub(r"(?<=\d)\s*x\s*(?=\d)", "*", expr)
    if not _ARITH_CHARS.match(expr) or not re.search(r"\d\s*[-+*/%]\s*[\d(]", expr):
        return None
    return expr.replace("%", "/100")
