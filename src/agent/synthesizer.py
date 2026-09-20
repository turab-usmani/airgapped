"""Grounded synthesizer + citation enforcer.

The synthesizer only ever sees chunks that passed the RBAC filter and the relevance gate, plus sandbox tool
output. The enforcer then (1) canonicalises citations, (2) strips citations that do not correspond to provided
context (hallucinated / unauthorised), (3) converts any un-cited, un-attributable answer into the refusal, and
(4) flags numbers in the answer that appear in no source.
"""
from __future__ import annotations

import re

from src import citations as cit
from src.agent.llm import LLMError, get_llm
from src.agent.state import AgentState
from src.agent.text import content_terms, coverage, numbers_in, sentences, term_set
from src.config import REFUSAL_TEXT

SYNTH_SYSTEM = f"""You are the Meridian Systems intranet copilot running fully offline.
Answer the staff question using ONLY the SOURCES and TOOL RESULTS below.
Rules:
1. After every factual statement put the citation of the source it came from, copied exactly from its "cite as"
   field, e.g. [engineering_sop_v2.pdf, p. 2] or [SQLite: projects]. Never invent citations.
2. Copy numbers from TOOL RESULTS exactly. Never do arithmetic yourself.
3. If the sources do not contain the answer, reply with exactly this sentence and nothing else:
   {REFUSAL_TEXT}
4. Be concise: 1-4 sentences, no preamble, no speculation."""

_SYN = {
    "minimum": {"least", "min", "minimum"}, "maximum": {"most", "max", "maximum", "limit", "<="},
    "length": {"long", "character", "length"}, "advance": {"before", "prior", "advance", "ahead"},
    "receive": {"get", "entitle", "entitlement", "receive"}, "allowed": {"permitted", "limit", "allowed", "<="},
    "hour": {"hour", "time"}, "approval": {"approval", "approve", "sign-off"},
    "get": {"receive", "get", "entitle"}, "long": {"length", "long"}, "time": {"hour", "minute", "time"},
}


def is_refusal(text: str) -> bool:
    t = re.sub(r"\s+", " ", (text or "").strip().lower())
    return t.startswith(REFUSAL_TEXT.lower()[:40]) or (REFUSAL_TEXT.lower()[:-1] in t and len(t) < len(REFUSAL_TEXT) + 40)


def _cov(q_terms: list[str], text: str) -> float:
    if not q_terms:
        return 0.0
    ts = term_set(text)
    return sum(1 for t in q_terms if t in ts or (_SYN.get(t, set()) & ts)) / len(q_terms)


# ----------------------------------------------------------------------------- context rendering
def _fmt_num(v) -> str:
    if isinstance(v, bool) or v is None:
        return str(v)
    if isinstance(v, int):
        return f"{v:,}"
    if isinstance(v, float):
        return f"{v:,.2f}".rstrip("0").rstrip(".") if v != int(v) else f"{int(v):,}"
    return str(v)


def render_tool(calc: dict) -> str:
    if calc.get("tool") == "sql":
        head = " | ".join(calc["columns"])
        rows = "\n".join(" | ".join(_fmt_num(x) for x in r) for r in calc["rows"][:30])
        body = f"query: {calc['code']}\nresult columns: {head}\n{rows or '(no rows)'}"
    else:
        body = f"code: {calc['code']}\nresult: {calc['result']}"
    cites = " ".join(calc.get("citations") or []) or "(computed)"
    return f"[T1] cite as: {cites}\n{body}"


def render_context(chunks: list[dict], calc: dict | None) -> str:
    parts = []
    if chunks:
        parts.append("SOURCES:")
        for i, c in enumerate(chunks, 1):
            parts.append(f"[S{i}] cite as: {c['citation']} | section: {c.get('section_title') or '-'}\n{c['text']}")
    if calc and calc.get("status") == "ok":
        parts.append("TOOL RESULTS:\n" + render_tool(calc))
    return "\n\n".join(parts)


# ----------------------------------------------------------------------------- deterministic synthesis
def _describe(col: str) -> str:
    m = re.match(r"^(sum|avg|max|min)_(.+)$", col)
    words = {"sum": "total", "avg": "average", "max": "maximum", "min": "minimum"}
    base = (m.group(2) if m else col).replace("_usd", " (USD)").replace("_", " ")
    if col == "row_count":
        return "number of matching records"
    if m and base.startswith(("total", "average")):
        return base
    return f"{words[m.group(1)]} {base}" if m else base


def deterministic_calc_sentence(calc: dict) -> str:
    cite = " ".join(calc.get("citations") or [])
    if calc["tool"] == "python":
        return f"The computed result is {_fmt_num(calc['result'])}. {cite}".strip()
    cols, rows = calc["columns"], calc["rows"]
    if not rows:
        return f"The query returned no matching records. {cite}".strip()
    if len(rows) == 1 and len(cols) == 1:
        return f"The {_describe(cols[0])} is {_fmt_num(rows[0][0])} {cite}."
    if len(rows) == 1:
        pairs = ", ".join(f"{_describe(c)}: {_fmt_num(v)}" for c, v in zip(cols, rows[0]))
        return f"{pairs} {cite}."
    lines = ["- " + ", ".join(f"{_describe(c)}: {_fmt_num(v)}" for c, v in zip(cols, r)) for r in rows[:20]]
    return f"Results {cite}:\n" + "\n".join(lines)


def extractive_answer(question: str, chunks: list[dict], max_sentences: int = 2) -> str | None:
    q_terms = content_terms(question)
    if not q_terms:
        return None
    scored = []
    for rank, c in enumerate(chunks):
        sec = c.get("section_title") or ""
        for s in sentences(c["text"]):
            if len(s) < 12:
                continue
            cs = _cov(q_terms, s)
            cx = _cov(q_terms, s + " " + sec)
            if cs < 0.34 or cx < 0.5:
                continue
            bonus = 0.05 if re.search(r"\d", s) and re.search(r"\b(how|what|when|who|which)\b", question, re.I) else 0
            scored.append((0.6 * cs + 0.4 * cx + bonus - 0.01 * rank, s, c))
    if not scored:
        return None
    scored.sort(key=lambda x: -x[0])
    picked, covered = [], set()
    for score, s, c in scored:
        terms = {t for t in q_terms if _cov([t], s)}
        if picked and (score < scored[0][0] - 0.12 or terms <= covered):
            continue
        picked.append((s, c))
        covered |= terms
        if len(picked) >= max_sentences:
            break
    out = []
    for s, c in picked:
        s = s.strip()
        if s.startswith("|") or (not s.endswith((".", ":", ";")) and len(s.split()) < 16):
            s = f"{(c.get('section_title') or 'Source').split(' / ')[0]}: {s.strip('| ').replace(' | ', ', ')}"
        out.append(f"{s.rstrip('.')} {c['citation']}.")
    return " ".join(out)


# ----------------------------------------------------------------------------- nodes
def synthesize_node(state: AgentState) -> dict:
    q = state["question"]
    chunks = state.get("chunks") or []
    calc = state.get("calc") or {}
    calc_ok = calc.get("status") == "ok"
    if not chunks and not calc_ok:
        reason = {"denied": "rbac_denied"}.get(calc.get("status"), "no_authorized_context")
        return {"draft": REFUSAL_TEXT, "refusal_reason": reason}

    llm = get_llm()
    if llm.is_mock:
        parts = []
        if calc_ok:
            parts.append(deterministic_calc_sentence(calc))
        if chunks and (state.get("route") != "calculation_sql" or not calc_ok):
            ext = extractive_answer(q, chunks)
            if ext:
                parts.append(ext)
        if not parts:
            return {"draft": REFUSAL_TEXT, "refusal_reason": "not_in_context"}
        return {"draft": "\n".join(parts)}

    user = f"{render_context(chunks, calc if calc_ok else None)}\n\nQUESTION: {q}\nANSWER:"
    try:
        text, meta = llm.chat(SYNTH_SYSTEM, user, max_tokens=400)
        return {"draft": text, "llm_calls": [{"node": "synthesizer", **meta}]}
    except LLMError as exc:
        # degrade to deterministic synthesis rather than failing the request
        parts = [deterministic_calc_sentence(calc)] if calc_ok else []
        if chunks and (ext := extractive_answer(q, chunks)):
            parts.append(ext)
        return {"draft": "\n".join(parts) or REFUSAL_TEXT, "warnings": [f"synthesizer fallback: {exc}"[:200]]}


def enforce_node(state: AgentState) -> dict:
    draft = state.get("draft") or ""
    chunks = state.get("chunks") or []
    calc = state.get("calc") or {}
    calc_ok = calc.get("status") == "ok"
    warnings: list[str] = []

    def refuse(reason: str) -> dict:
        return {"answer": REFUSAL_TEXT, "citations": [], "refused": True,
                "refusal_reason": state.get("refusal_reason") or reason, "warnings": warnings}

    if not draft.strip() or is_refusal(draft):
        return refuse("not_in_context")

    allowed = {c["citation"] for c in chunks} | set(calc.get("citations") or [] if calc_ok else [])
    clean, valid, removed = cit.enforce(draft, allowed)
    if removed:
        warnings.append(f"removed {len(removed)} citation(s) not backed by authorised context: {removed[:3]}")

    if not valid:
        if calc_ok and calc.get("citations"):
            clean = f"{clean} {calc['citations'][0]}"
            valid = [calc["citations"][0]]
            warnings.append("citation auto-attached from tool output")
        elif calc_ok and calc.get("tool") == "python" and not calc.get("tables"):
            pass  # pure arithmetic: grounded in the executed expression, shown in the trace
        else:
            a_terms = content_terms(clean)
            best = max(chunks, key=lambda c: coverage(a_terms, c["text"]), default=None)
            if best is not None and a_terms and coverage(a_terms, best["text"]) >= 0.6:
                clean = f"{clean.rstrip()} {best['citation']}"
                valid = [best["citation"]]
                warnings.append("answer had no citation; attributed to best-matching chunk")
            else:
                warnings.append("answer had no verifiable citation")
                return refuse("ungrounded_answer")

    # numbers that appear in no source/tool output are suspicious (hallucinated arithmetic, invented limits)
    ctx_nums = set()
    for c in chunks:
        ctx_nums |= numbers_in(c["text"])
    if calc_ok:
        ctx_nums |= numbers_in(str(calc.get("rows") or calc.get("result")))
        ctx_nums |= numbers_in(calc.get("code", ""))
    ans_nums = numbers_in(cit.CITE_RE.sub("", clean))
    if unsupported := sorted(n for n in ans_nums if n not in ctx_nums and abs(n) >= 2):
        warnings.append(f"numbers not found in any source: {unsupported[:5]}")

    return {"answer": clean, "citations": valid, "refused": False, "refusal_reason": None, "warnings": warnings}

