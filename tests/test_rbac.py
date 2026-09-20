"""RBAC enforcement at the retrieval layer, the calculation layer and end-to-end."""
from __future__ import annotations

import pytest

from src.agent.calculator import authorized_tables
from src.agent.graph import run_query
from src.agent.retriever import authorized, rbac_filter, search
from src.agent.sandbox import SandboxError, run_sql
from src.config import REFUSAL_TEXT, ROLES, accessible_tiers
from src.ingestion.catalog import load_catalog

PROBES = [
    "How many days of annual leave do full-time employees receive?",
    "Who approves leave longer than 10 days and how long are leave records retained?",
    "What is the maximum p95 latency allowed for the production API?",
    "Deployment checklist change ticket staging soak rollback",
    "Q3 budget cap and spend per department",
    "Hardware BOM unit cost and quantity",
    "office hours and password rules",
]
BUILTIN = {"engineering_sop_v2.pdf", "hr_leave_policy.pdf", "company_handbook.pdf", "q3_project_budget.xlsx"}


def doc_roles() -> dict[str, list[str]]:
    from src.ingestion.ingest import load_manifest

    return {name: m["allowed_roles"] for name, m in load_manifest()["documents"].items()}


def test_role_matrix():
    assert accessible_tiers("public") == ("public",)
    assert set(accessible_tiers("engineering")) == {"public", "engineering"}
    assert set(accessible_tiers("hr")) == {"public", "hr"}
    assert set(accessible_tiers("finance")) == {"public", "finance"}
    assert set(accessible_tiers("admin")) == {"public", "engineering", "hr", "finance"}
    assert accessible_tiers("intruder") == ()  # unknown roles fail closed
    assert accessible_tiers("") == ()


def test_filter_shape():
    f = rbac_filter(["public", "hr"])
    cond = f.must[0]
    assert cond.key == "allowed_roles"
    assert set(cond.match.any) == {"public", "hr"}


def test_post_filter_helper():
    assert authorized({"allowed_roles": ["hr"]}, ["public", "hr"])
    assert not authorized({"allowed_roles": ["hr"]}, ["public", "engineering"])
    assert not authorized({}, ["public"])


@pytest.mark.parametrize("role", [r for r in ROLES])
def test_retrieval_never_returns_unauthorised_chunks(indexed, role):
    tiers = list(accessible_tiers(role))
    for q in PROBES:
        out = search(q, tiers, min_relevance=0.0, top_k=50, window=1.0)  # no relevance gate: inspect every candidate
        assert out["stats"]["rbac_violations_blocked"] == 0
        for c in out["chunks"]:
            assert set(c["allowed_roles"]) & set(tiers), (role, q, c["citation"])
            assert set(doc_roles()[c["source_file"]]) & set(tiers)


def test_engineering_cannot_see_hr_or_finance(indexed):
    out = search("annual leave entitlement days carry over", ["public", "engineering"], min_relevance=0.0, top_k=50, window=1.0)
    files = {c["source_file"] for c in out["chunks"]}
    assert "hr_leave_policy.pdf" not in files and "q3_project_budget.xlsx" not in files


def test_admin_sees_everything(indexed):
    out = search("annual leave entitlement", list(accessible_tiers("admin")), min_relevance=0.0, top_k=50, window=1.0)
    assert {c["source_file"] for c in out["chunks"]} >= BUILTIN


def test_authorized_tables_per_role(indexed):
    cat = load_catalog()
    assert set(authorized_tables(cat, accessible_tiers("public"))) == set()
    assert set(authorized_tables(cat, accessible_tiers("engineering"))) == {"projects", "incidents"}
    assert set(authorized_tables(cat, accessible_tiers("hr"))) == set()
    assert set(authorized_tables(cat, accessible_tiers("finance"))) == {
        "projects", "incidents", "hardware_bom", "department_spend"}


def test_sql_sandbox_blocks_unauthorised_table(indexed):
    cat = load_catalog()
    eng = {t: m["db_alias"] for t, m in authorized_tables(cat, accessible_tiers("engineering")).items()}
    with pytest.raises(SandboxError):
        run_sql("SELECT SUM(q3_budget_cap_usd) FROM department_spend", allowed_tables=eng,
                databases=cat["databases"])
    with pytest.raises(SandboxError):  # even via a subquery
        run_sql("SELECT (SELECT COUNT(*) FROM hardware_bom) FROM projects", allowed_tables=eng,
                databases=cat["databases"])
    ok = run_sql("SELECT COUNT(*) FROM projects", allowed_tables=eng, databases=cat["databases"])
    assert ok.rows == [[12]]


@pytest.mark.parametrize("role,question", [
    ("engineering", "How many days of annual leave do full-time employees receive?"),
    ("engineering", "What is the Q3 budget cap for the Engineering department?"),
    ("hr", "What is the maximum p95 latency allowed for the production API?"),
    ("public", "What is the total budget of all active projects?"),
    ("hr", "What is the total cost of the Hardware_BOM?"),
    ("nobody", "What are the core office hours?"),
])
def test_end_to_end_refusals(indexed, role, question):
    r = run_query(question, role)
    assert r["refused"] is True
    assert r["answer"] == REFUSAL_TEXT
    assert r["citations"] == [] and r["sources"] == []


def test_same_question_answered_for_authorised_role(indexed):
    denied = run_query("What is the Q3 budget cap for the Engineering department?", "engineering")
    allowed = run_query("What is the Q3 budget cap for the Engineering department?", "finance")
    assert denied["refused"] and not allowed["refused"]
    assert "850,000" in allowed["answer"]
    assert "[q3_project_budget.xlsx, Sheet: Department_Spend]" in allowed["citations"]


def test_trace_never_names_restricted_tables(indexed):
    import json

    for role, q in [("engineering", "What is the Q3 budget cap for the Engineering department?"),
                    ("public", "What is the total budget of all active projects?"),
                    ("hr", "What is the total cost of the Hardware_BOM?")]:
        r = run_query(q, role)
        visible = set(authorized_tables(load_catalog(), accessible_tiers(role)))
        blob = json.dumps(r)
        for t in load_catalog()["tables"]:
            if t not in visible:
                assert t not in blob, (role, t)
