"""Router, deterministic planner and end-to-end answers in mock-LLM mode."""
from __future__ import annotations

import sqlite3

import pytest

from src.agent.graph import run_query
from src.agent.planner import PlanError, arithmetic_expr, heuristic_sql
from src.agent.router import heuristic_route
from src.config import get_settings
from src.ingestion.catalog import load_catalog


@pytest.mark.parametrize("question,route", [
    ("What is the maximum p95 latency allowed for the production API?", "rag_lookup"),
    ("How many days of annual leave do full-time employees receive?", "rag_lookup"),
    ("What is the minimum password length?", "rag_lookup"),
    ("What is the total budget in USD of all active projects?", "calculation_sql"),
    ("How many critical severity incidents were there?", "calculation_sql"),
    ("What is the Q3 budget cap for the Engineering department?", "calculation_sql"),
    ("What is 12 * 9800 + 15% of 4250?", "calculation_sql"),
    ("According to the SOP, what is the total cost of the MS-Core-2 servers in the Hardware BOM?", "hybrid"),
])
def test_heuristic_router(indexed, question, route):
    assert heuristic_route(question, load_catalog()["tables"])[0] == route


def _truth(sql):
    con = sqlite3.connect(get_settings().path(get_settings().sqlite_path))
    try:
        return con.execute(sql).fetchone()[0]
    finally:
        con.close()


def test_planner_sql_matches_ground_truth(indexed):
    t = load_catalog()["tables"]
    sql, _ = heuristic_sql("What is the total budget of all active projects?", t["projects"])
    assert "SUM" in sql and "'Active'" in sql
    sql, _ = heuristic_sql("How many projects are over budget?", t["projects"])
    assert '"spent_usd" > "budget_usd"' in sql
    with pytest.raises(PlanError):  # unresolved entity -> never guess
        heuristic_sql("How many incidents did the Tokyo office log?", t["incidents"])


def test_arithmetic_extraction():
    assert eval(arithmetic_expr("What is 12 * 9800 + 15% of 4250?")) == pytest.approx(118237.5)  # noqa: S307
    assert arithmetic_expr("What is the p95 latency?") is None


@pytest.mark.parametrize("role,question,truth_sql,cite", [
    ("engineering", "What is the total budget in USD of all active projects?",
     "SELECT SUM(budget_usd) FROM projects WHERE status='Active'", "[SQLite: projects]"),
    ("finance", "How many critical severity incidents were there?",
     "SELECT COUNT(*) FROM incidents WHERE severity='Critical'", "[SQLite: incidents]"),
    ("engineering", "What is the average resolution time in minutes for critical incidents?",
     "SELECT ROUND(AVG(resolution_minutes), 2) FROM incidents WHERE severity='Critical'", "[SQLite: incidents]"),
])
def test_calculation_exact(indexed, role, question, truth_sql, cite):
    r = run_query(question, role)
    expected = _truth(truth_sql)
    assert not r["refused"]
    assert r["route"] == "calculation_sql"
    assert f"{expected:,.2f}".rstrip("0").rstrip(".") in r["answer"]
    assert r["citations"] == [cite]
    assert r["trace"]["executed"]["tool"] == "sql"


@pytest.mark.parametrize("role,question,file,needle", [
    ("engineering", "What is the maximum p95 latency allowed for the production API under the SLA?",
     "engineering_sop_v2.pdf", "250 ms"),
    ("hr", "How many days of annual leave do full-time employees receive?", "hr_leave_policy.pdf", "25 days"),
    ("public", "What is the minimum password length?", "company_handbook.pdf", "14 characters"),
])
def test_rag_answers_are_cited(indexed, role, question, file, needle):
    r = run_query(question, role)
    assert not r["refused"]
    assert needle in r["answer"]
    assert any(c.startswith(f"[{file}, p. ") for c in r["citations"])
    assert all(s["source_file"] == file for s in r["sources"] if s["type"] == "chunk")


def test_out_of_scope_refused(indexed):
    for q in ("What is the capital of Australia?", "What is the company's policy on bringing pets to the office?"):
        assert run_query(q, "admin")["refused"]
