"""Tiny, dependency-free text utilities used by the deterministic (mock / fallback) components."""
from __future__ import annotations

import re

STOPWORDS = frozenset("""
a an the and or of to in on for with by at from is are was were be been being do does did what which who whom
whose when where why how this that these those it its as into than then there their they them our we you your
i me my can could should would will shall may might must not no yes any all each per about over under via if
much many tell give show list please also has have had get got whats s
""".split())

# Words that carry no discriminative meaning inside this corpus.
GENERIC = frozenset("meridian systems company policy employee staff internal document documents according say says".split())

LEMMA = {
    "spent": "spend", "spending": "spend", "spends": "spend", "expenditure": "spend",
    "costs": "cost", "costing": "cost", "priced": "cost", "price": "cost",
    "minutes": "minute", "mins": "minute",
    "resolve": "resolution", "resolved": "resolution", "resolving": "resolution", "resolutions": "resolution",
    "budgets": "budget", "budgeted": "budget",
    "quantities": "quantity", "qty": "quantity", "units": "quantity",
    "projects": "project", "incidents": "incident", "departments": "department", "dept": "department",
    "utilisation": "utilization", "utilised": "utilization",
    "approve": "approval", "approved": "approval", "approves": "approval", "approver": "approval",
    "days": "day", "hours": "hour", "weeks": "week", "months": "month", "years": "year",
    "characters": "character", "passwords": "password",
}


def stem(word: str) -> str:
    w = word.lower()
    if w in LEMMA:
        return LEMMA[w]
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9][a-z0-9\-']*", (text or "").lower())


def content_terms(text: str) -> list[str]:
    """Stemmed, stopword-free terms in order (duplicates removed)."""
    seen, out = set(), []
    for w in words(text):
        w = w.strip("'-")
        if not w or w in STOPWORDS or w in GENERIC:
            continue
        t = stem(w)
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def term_set(text: str) -> set[str]:
    out = set()
    for w in words(text):
        w = w.strip("'-")
        if w and w not in STOPWORDS:
            out.add(stem(w))
            out.update(stem(p) for p in re.split(r"[-_]", w) if p)
    return out


def coverage(query_terms: list[str], text: str) -> float:
    if not query_terms:
        return 0.0
    ts = term_set(text)
    return sum(1 for t in query_terms if t in ts) / len(query_terms)


def sentences(text: str) -> list[str]:
    """Split prose into sentences but keep table rows / list lines whole."""
    out = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("|") or len(line) < 120:
            out.append(line)
            continue
        out.extend(s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", line) if s.strip())
    return out


NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def numbers_in(text: str) -> set[float]:
    out = set()
    for m in NUM_RE.findall(text or ""):
        try:
            out.add(round(float(m.replace(",", "")), 4))
        except ValueError:
            pass
    return out
