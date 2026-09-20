"""Router node: rag_lookup | calculation_sql | hybrid."""
from __future__ import annotations

import re

from src.agent.llm import LLMError, get_llm
from src.agent.planner import MIN_TABLE_SCORE, arithmetic_expr, detect_agg, score_tables
from src.agent.state import AgentState
from src.ingestion.catalog import load_catalog

ROUTES = ("rag_lookup", "calculation_sql", "hybrid")
QUANT_RE = re.compile(
    r"\b(how many|how much|total|sum|average|avg|mean|median|count|number of|percent\w*|ratio|calculate|compute|"
    r"budget|cost|spend|spent|price|amount|usd|minutes|quantity|headcount|utili[sz]ation|remaining|"
    r"over budget|exceed\w*)\b|\$|%",
    re.I,
)
DOC_RE = re.compile(
    r"\b(policy|policies|sop|procedure|handbook|according to|allowed|rule|rules|sla|guideline|checklist|"
    r"requirement|required|must|approval chain|entitle\w*)\b",
    re.I,
)
STRONG_TABLE_SCORE = 4.5

ROUTER_SYSTEM = """You route questions for an offline company intranet assistant.
Choose exactly one route:
- "rag_lookup": the answer is a fact written in documents (policies, SOPs, handbooks, specifications, rules, limits, procedures).
- "calculation_sql": the answer needs counting, summing, averaging, comparing or other arithmetic over the structured tables listed below, or explicit math.
- "hybrid": the answer needs BOTH a fact from a written document AND a calculation over the tables.
Questions about leave, office hours, passwords, SLAs, deployment rules or approvals are rag_lookup unless they ask for arithmetic over a table.
Respond with JSON: {"route": "...", "reason": "<= 15 words"}."""

ROUTER_SCHEMA = {
    "type": "object",
    "properties": {"route": {"type": "string", "enum": list(ROUTES)}, "reason": {"type": "string"}},
    "required": ["route", "reason"],
}

FEW_SHOT = """Examples:
Q: What is the maximum p95 latency allowed under the SLA? -> {"route": "rag_lookup", "reason": "SLA limit stated in SOP"}
Q: What is the total budget of all active projects? -> {"route": "calculation_sql", "reason": "sum over projects table"}
Q: How many High severity incidents were resolved? -> {"route": "calculation_sql", "reason": "count over incidents"}
Q: Does the total cost of MS-Core-2 servers in the BOM fit the spec in the SOP? -> {"route": "hybrid", "reason": "needs SOP spec plus BOM sum"}
Q: How many days of annual leave do employees get? -> {"route": "rag_lookup", "reason": "entitlement written in HR policy"}"""


def heuristic_route(question: str, tables: dict, visible: set[str] | None = None) -> tuple[str, str]:
    """`visible` = tables the caller may read; names of other tables are never put in the (user-visible) reason."""
    if arithmetic_expr(question):
        return "calculation_sql", "explicit arithmetic expression"
    matches = score_tables(question, tables)
    top = matches[0] if matches else None
    if top and top.score >= MIN_TABLE_SCORE and (QUANT_RE.search(question) or detect_agg(question)
                                                or top.score >= STRONG_TABLE_SCORE):
        shown = visible is None or top.name in visible
        detail = (f"{top.name} ({top.score}): {', '.join(top.matched[:4])}" if shown
                  else f"restricted source ({top.score})")
        if DOC_RE.search(question):
            return "hybrid", f"quantitative + document cues; table match {detail}"
        return "calculation_sql", f"structured-data match {detail}"
    return "rag_lookup", "qualitative / document question" + (f"; best table score {top.score}" if top else "")


def redact(text: str, tables: dict, visible: set[str]) -> str:
    for name in tables:
        if name not in visible:
            text = re.sub(r"\b" + re.escape(name) + r"\b", "[restricted]", text)
    return text


def _table_summary(tables: dict) -> str:
    lines = []
    for name, m in tables.items():
        cols = ", ".join(c["name"] for c in m["columns"])
        lines.append(f"- {name}: {m.get('description', '')[:110]} (columns: {cols})")
    return "\n".join(lines) or "- (none)"


def route_node(state: AgentState) -> dict:
    q = state["question"]
    tables = load_catalog().get("tables", {})
    tiers = set(state.get("tiers", []))
    visible = {t for t, m in tables.items() if tiers & set(m["allowed_roles"])}
    h_route, h_reason = heuristic_route(q, tables, visible)
    llm = get_llm()
    if llm.is_mock:
        return {"route": h_route, "route_reason": h_reason, "route_source": "heuristic"}
    user = f"Structured tables:\n{_table_summary(tables)}\n\n{FEW_SHOT}\n\nQ: {q} ->"
    try:
        out, meta = llm.chat_json(ROUTER_SYSTEM, user, ROUTER_SCHEMA, max_tokens=80)
        route = out.get("route")
        if route not in ROUTES:
            raise LLMError(f"invalid route {route!r}")
        reason = redact(str(out.get("reason", ""))[:160], tables, visible)
        # Guardrail: a "calculation" with no structured source and no arithmetic is really a document lookup.
        if route != "rag_lookup" and h_route == "rag_lookup" and not arithmetic_expr(q):
            top = score_tables(q, tables)
            if not top or top[0].score < MIN_TABLE_SCORE:
                reason += " | overridden: no structured source matches"
                route = "rag_lookup"
        return {"route": route, "route_reason": reason, "route_source": "llm",
                "llm_calls": [{"node": "router", **meta}]}
    except LLMError as exc:
        return {"route": h_route, "route_reason": f"{h_reason} (LLM router failed: {exc})"[:300],
                "route_source": "heuristic_fallback", "warnings": [f"router fallback: {exc}"[:200]]}
