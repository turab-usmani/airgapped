"""LangGraph state machine.

            ┌──────────── rag_lookup ───────────┐
  router ───┼──────────── hybrid ─────► retrieve ──► (hybrid) calculate ──┐
            └──── calculation_sql ──► calculate ──(no source / denied)──► retrieve
                                                                           ▼
                                                    synthesize ──► enforce_citations ──► END
"""
from __future__ import annotations

import time
from functools import lru_cache, wraps

from langgraph.graph import END, START, StateGraph

from src.agent.calculator import calculate_node
from src.agent.llm import get_llm
from src.agent.retriever import retrieve_node
from src.agent.router import route_node
from src.agent.state import AgentState
from src.agent.synthesizer import enforce_node, synthesize_node
from src.config import REFUSAL_TEXT, accessible_tiers


def _summarize(name: str, out: dict) -> dict:
    if name == "router":
        return {"route": out.get("route"), "reason": out.get("route_reason"), "via": out.get("route_source")}
    if name == "retrieve":
        st = out.get("retrieval", {})
        return {**{k: st.get(k) for k in ("tiers", "candidates", "kept", "max_score", "threshold", "fusion",
                                          "rbac_violations_blocked")},
                "hits": [{"citation": c["citation"], "score": c["score"], "rrf": c["rrf_score"]}
                         for c in out.get("chunks", [])]}
    if name == "calculate":
        c = out.get("calc", {})
        return {k: c.get(k) for k in ("status", "planner", "tool", "code", "tables", "reason", "exec_ms", "truncated")
                if c.get(k) is not None}
    if name == "synthesize":
        return {"draft_chars": len(out.get("draft") or "")}
    if name == "enforce_citations":
        return {"valid_citations": out.get("citations"), "refused": out.get("refused"),
                "warnings": out.get("warnings")}
    return {}


def _timed(name: str, fn):
    @wraps(fn)
    def wrapper(state: AgentState) -> dict:
        t0 = time.perf_counter()
        out = fn(state)
        ms = round((time.perf_counter() - t0) * 1000, 1)
        return {**out, "trace": [{"node": name, "ms": ms, **_summarize(name, out)}]}

    return wrapper


def after_router(state: AgentState) -> str:
    return "calculate" if state["route"] == "calculation_sql" else "retrieve"


def after_retrieve(state: AgentState) -> str:
    if state["route"] == "hybrid" and not state.get("calc_done"):
        return "calculate"
    return "synthesize"


def after_calculate(state: AgentState) -> str:
    # A "calculation" that found no usable/authorised structured source falls back to document retrieval.
    if state.get("calc", {}).get("status") != "ok" and not state.get("retrieval_done"):
        return "retrieve"
    return "synthesize"


@lru_cache
def build_graph():
    g = StateGraph(AgentState)
    g.add_node("router", _timed("router", route_node))
    g.add_node("retrieve", _timed("retrieve", retrieve_node))
    g.add_node("calculate", _timed("calculate", calculate_node))
    g.add_node("synthesize", _timed("synthesize", synthesize_node))
    g.add_node("enforce_citations", _timed("enforce_citations", enforce_node))
    g.add_edge(START, "router")
    g.add_conditional_edges("router", after_router, {"retrieve": "retrieve", "calculate": "calculate"})
    g.add_conditional_edges("retrieve", after_retrieve, {"calculate": "calculate", "synthesize": "synthesize"})
    g.add_conditional_edges("calculate", after_calculate, {"retrieve": "retrieve", "synthesize": "synthesize"})
    g.add_edge("synthesize", "enforce_citations")
    g.add_edge("enforce_citations", END)
    return g.compile()


ROUTE_LABEL = {"rag_lookup": "RAG", "calculation_sql": "SQL/Calc", "hybrid": "Hybrid"}


def run_query(question: str, role: str) -> dict:
    """Run the agent and return an API-ready payload."""
    t0 = time.perf_counter()
    role = (role or "").strip().lower()
    tiers = list(accessible_tiers(role))
    if not tiers:
        return {"answer": REFUSAL_TEXT, "refused": True, "refusal_reason": "unknown_role", "route": None,
                "route_label": None, "citations": [], "sources": [], "trace": {"latency_ms": 0, "steps": []}}
    state = build_graph().invoke({"question": question.strip(), "role": role, "tiers": tiers,
                                  "trace": [], "llm_calls": [], "warnings": []})
    latency = round((time.perf_counter() - t0) * 1000, 1)

    chunks = state.get("chunks") or []
    calc = state.get("calc") or {}
    valid = state.get("citations") or []
    sources = []
    for label in valid:
        for c in chunks:
            if c["citation"] == label:
                sources.append({"citation": label, "type": "chunk", **{k: c.get(k) for k in (
                    "id", "text", "source_file", "section_title", "page_number", "sheet_name", "row_range",
                    "score", "rrf_score", "allowed_roles")}})
        if calc.get("status") == "ok" and label in (calc.get("citations") or []):
            sources.append({"citation": label, "type": "tool", "tool": calc.get("tool"), "code": calc.get("code"),
                            "columns": calc.get("columns"), "rows": (calc.get("rows") or [])[:50],
                            "result": calc.get("result"), "tables": calc.get("tables")})

    executed = None
    if calc.get("status") == "ok":
        executed = {"tool": calc["tool"], "code": calc["code"], "planner": calc.get("planner"),
                    "exec_ms": calc.get("exec_ms"), "tables": calc.get("tables")}
    attempts = calc.get("attempts") or []
    llm = get_llm()
    return {
        "answer": state.get("answer", REFUSAL_TEXT),
        "refused": bool(state.get("refused")),
        "refusal_reason": state.get("refusal_reason"),
        "route": state.get("route"),
        "route_label": ROUTE_LABEL.get(state.get("route") or "", "?"),
        "citations": valid,
        "sources": sources,
        "trace": {
            "latency_ms": latency,
            "role": role,
            "tiers": tiers,
            "llm": llm.name,
            "route_reason": state.get("route_reason"),
            "route_source": state.get("route_source"),
            "executed": executed,
            "calc_status": calc.get("status"),
            "calc_attempts": attempts,
            "retrieval": state.get("retrieval"),
            "steps": state.get("trace", []),
            "llm_calls": state.get("llm_calls", []),
            "warnings": state.get("warnings", []),
        },
    }
