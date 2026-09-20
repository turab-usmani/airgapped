"""Sandboxed calculation / SQL node.

Flow: RBAC intent check (metadata only) -> plan (local LLM, or deterministic planner in mock mode / as fallback)
-> execute in sandbox (read-only SQL or restricted Python) -> exact result + executed code for audit.
"""
from __future__ import annotations

import logging
import sqlite3
from pathlib import Path

import pandas as pd

from src.agent import sandbox
from src.agent.llm import LLMError, get_llm
from src.agent.planner import MIN_TABLE_SCORE, PlanError, arithmetic_expr, heuristic_sql, score_tables
from src.agent.state import AgentState
from src.config import get_settings
from src.ingestion.catalog import load_catalog, ro_uri

log = logging.getLogger(__name__)

CALC_SYSTEM = """You write ONE read-only computation that answers a question over the tables below.
Prefer SQL (SQLite dialect). Use tool "python" only for arithmetic that SQL cannot express; in Python the
tables are pandas DataFrames with the same names (e.g. hardware_bom), `pd` and `math` are available, and you
must assign the final value to `result`. Never import modules, never write files.
Use exact column names and exact categorical values as listed. Use ROUND(x, 2) for averages.
If the tables cannot answer the question, return {"tool": "none", "code": ""}.
Respond with JSON: {"tool": "sql" | "python" | "none", "code": "..."}"""

CALC_SCHEMA = {
    "type": "object",
    "properties": {"tool": {"type": "string", "enum": ["sql", "python", "none"]}, "code": {"type": "string"}},
    "required": ["tool", "code"],
}


def authorized_tables(catalog: dict, tiers: list[str]) -> dict[str, dict]:
    return {t: m for t, m in catalog.get("tables", {}).items() if set(m["allowed_roles"]) & set(tiers)}


def schema_prompt(tables: dict[str, dict]) -> str:
    out = []
    for name, m in tables.items():
        cols = []
        for c in m["columns"]:
            vals = f" values: {', '.join(c['values'][:12])}" if c.get("values") and len(c["values"]) <= 12 else ""
            cols.append(f"    {c['name']} {c['type']}{vals}")
        out.append(f"TABLE {name}  -- {m.get('description', '')} ({m['row_count']} rows)\n" + "\n".join(cols))
    return "\n".join(out)


def load_frames(tables: dict[str, dict], catalog: dict) -> dict[str, pd.DataFrame]:
    frames = {}
    for name, m in tables.items():
        path = catalog["databases"].get(m["db_alias"])
        if not path:
            continue
        con = sqlite3.connect(ro_uri(Path(path)), uri=True)
        try:
            frames[name] = pd.read_sql_query(f'SELECT * FROM "{name}"', con)
        finally:
            con.close()
    return frames


def _execute(tool: str, code: str, tables: dict[str, dict], catalog: dict) -> dict:
    s = get_settings()
    if tool == "sql":
        r = sandbox.run_sql(code, allowed_tables={t: m["db_alias"] for t, m in tables.items()},
                            databases=catalog["databases"], row_limit=s.sql_row_limit, timeout_s=s.sql_timeout_s)
        return {"tool": "sql", "code": r.sql, "columns": r.columns, "rows": r.rows, "truncated": r.truncated,
                "tables": r.tables_read, "exec_ms": r.ms}
    if tool == "python":
        frames = load_frames(tables, catalog)
        r = sandbox.run_python(code, frames)
        return {"tool": "python", "code": r.code, "result": r.result, "tables": r.tables_used, "exec_ms": r.ms}
    raise sandbox.SandboxError(f"unknown tool {tool!r}")


def _heuristic_plan(question: str, target: str | None, tables: dict[str, dict]) -> tuple[str, str, str]:
    if expr := arithmetic_expr(question):
        return "python", f"result = {expr}", "arithmetic expression"
    if not target:
        raise PlanError("no structured table matches the question")
    sql, expl = heuristic_sql(question, tables[target])
    return "sql", sql, expl


def calculate_node(state: AgentState) -> dict:
    q, tiers = state["question"], state.get("tiers", [])
    catalog = load_catalog()
    all_tables = catalog.get("tables", {})
    allowed = authorized_tables(catalog, tiers)
    llm = get_llm()
    llm_calls: list[dict] = []
    attempts: list[dict] = []

    matches = score_tables(q, all_tables)
    best = matches[0] if matches and matches[0].score >= MIN_TABLE_SCORE else None
    best_allowed = next((m for m in matches if m.name in allowed and m.score >= MIN_TABLE_SCORE), None)
    is_arith = arithmetic_expr(q) is not None

    # ---- RBAC intent gate (uses metadata only; never reveals restricted names to the user)
    if best and best.name not in allowed and not is_arith and \
            (best_allowed is None or best_allowed.score < 0.75 * best.score):
        log.info("calc denied: role tiers %s, question targets %s", tiers, best.name)
        return {"calc_done": True, "calc": {
            "status": "denied", "reason": "question targets a structured source outside your role",
            "candidates": [{"table": m.name, "score": m.score} for m in matches[:3] if m.name in allowed]}}

    target = best_allowed.name if best_allowed else None
    plan_tables = allowed
    plan: tuple[str, str, str] | None = None

    if not llm.is_mock and (allowed or is_arith):
        prompt = f"TABLES:\n{schema_prompt(allowed) or '(none)'}\n\nQUESTION: {q}"
        for _attempt in range(2):
            code = None
            try:
                out, meta = llm.chat_json(CALC_SYSTEM, prompt, CALC_SCHEMA, max_tokens=320)
                llm_calls.append({"node": "calculator", **meta})
                tool, code = out.get("tool"), (out.get("code") or "").strip()
                if tool == "none" or not code:
                    attempts.append({"source": "llm", "tool": "none"})
                    break
                res = _execute(tool, code, plan_tables, catalog)
                return {"calc_done": True, "llm_calls": llm_calls, "calc": {
                    "status": "ok", "planner": "llm", "attempts": attempts, **_with_citations(res, all_tables)}}
            except (LLMError, sandbox.SandboxError) as exc:
                attempts.append({"source": "llm", "error": str(exc)[:300], "code": code})
                prompt += f"\n\nYour previous answer failed: {exc}. Fix it and answer again."
        # fall through to the deterministic planner

    try:
        plan = _heuristic_plan(q, target, plan_tables)
    except PlanError as exc:
        attempts.append({"source": "heuristic", "error": str(exc)})
        return {"calc_done": True, "llm_calls": llm_calls,
                "calc": {"status": "no_source", "reason": str(exc), "attempts": attempts}}
    tool, code, expl = plan
    try:
        res = _execute(tool, code, plan_tables, catalog)
    except sandbox.SandboxError as exc:
        attempts.append({"source": "heuristic", "code": code, "error": str(exc)})
        return {"calc_done": True, "llm_calls": llm_calls,
                "calc": {"status": "error", "reason": str(exc), "attempts": attempts}}
    return {"calc_done": True, "llm_calls": llm_calls, "calc": {
        "status": "ok", "planner": "heuristic" if llm.is_mock else "heuristic_fallback", "explanation": expl,
        "attempts": attempts, **_with_citations(res, all_tables)}}


def _with_citations(res: dict, tables: dict) -> dict:
    res["citations"] = [tables[t]["citation"] for t in res.get("tables", []) if t in tables]
    return res
