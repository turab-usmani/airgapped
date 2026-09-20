"""Citation formatting, normalisation, enforcement and chunk metadata."""
from __future__ import annotations

import pytest

from src import citations as cit
from src.agent.synthesizer import enforce_node, is_refusal
from src.config import REFUSAL_TEXT
from src.ingestion.chunker import chunk_blocks
from src.ingestion.parsers import Block

CHUNK = {"citation": "[engineering_sop_v2.pdf, p. 2]", "text": "Production API p95 latency <= 250 ms. Monthly uptime >= 99.95%."}


def test_canonical_formats():
    assert cit.page_citation("hr_leave_policy.pdf", 3) == "[hr_leave_policy.pdf, p. 3]"
    assert cit.sheet_citation("q3_project_budget.xlsx", "Hardware_BOM") == "[q3_project_budget.xlsx, Sheet: Hardware_BOM]"
    assert cit.sql_citation("projects") == "[SQLite: projects]"


@pytest.mark.parametrize("raw,expected", [
    ("engineering_sop_v2.pdf, p. 2", "[engineering_sop_v2.pdf, p. 2]"),
    ("engineering_sop_v2.pdf, p.2", "[engineering_sop_v2.pdf, p. 2]"),
    ("engineering_sop_v2.pdf, page 2", "[engineering_sop_v2.pdf, p. 2]"),
    ("q3_project_budget.xlsx, Sheet: Hardware_BOM", "[q3_project_budget.xlsx, Sheet: Hardware_BOM]"),
    ("q3_project_budget.xlsx, sheet Hardware_BOM", "[q3_project_budget.xlsx, Sheet: Hardware_BOM]"),
    ("SQLite: incidents", "[SQLite: incidents]"),
    ("sqlite:incidents", "[SQLite: incidents]"),
    ("not a citation", None),
    ("x", None),
])
def test_normalize(raw, expected):
    assert cit.normalize(raw) == expected


def test_enforce_keeps_valid_and_strips_hallucinated():
    allowed = {"[engineering_sop_v2.pdf, p. 2]", "[SQLite: projects]"}
    text = ("The p95 limit is 250 ms [engineering_sop_v2.pdf, page 2]. Leave is 25 days [hr_leave_policy.pdf, p. 1]. "
            "Budget is 2,375,000 [sqlite: projects].")
    clean, valid, removed = cit.enforce(text, allowed)
    assert valid == ["[engineering_sop_v2.pdf, p. 2]", "[SQLite: projects]"]
    assert "[hr_leave_policy.pdf, p. 1]" in removed[0]
    assert "hr_leave_policy" not in clean
    assert "[engineering_sop_v2.pdf, p. 2]" in clean and "[SQLite: projects]" in clean


def test_enforce_splits_multi_citations():
    allowed = {"[a.pdf, p. 1]", "[b.pdf, p. 2]"}
    clean, valid, _ = cit.enforce("Fact [a.pdf, p. 1; b.pdf, p. 2].", allowed)
    assert valid == ["[a.pdf, p. 1]", "[b.pdf, p. 2]"]
    assert "[a.pdf, p. 1] [b.pdf, p. 2]" in clean


def test_enforce_strips_context_labels():
    clean, valid, _ = cit.enforce("The total is 2,375,000 [T1]. [SQLite: projects]", {"[SQLite: projects]"})
    assert "[T1]" not in clean and valid == ["[SQLite: projects]"]
    clean, _, _ = cit.enforce("Limit is 250 ms [S2] [a.pdf, p. 1].", {"[a.pdf, p. 1]"})
    assert clean == "Limit is 250 ms [a.pdf, p. 1]."


def test_enforce_leaves_non_citation_brackets():
    clean, valid, removed = cit.enforce("Step [optional] applies [a.pdf, p. 1].", {"[a.pdf, p. 1]"})
    assert "[optional]" in clean and valid == ["[a.pdf, p. 1]"] and not removed


def test_refusal_detection():
    assert is_refusal(REFUSAL_TEXT)
    assert is_refusal("  " + REFUSAL_TEXT.upper())
    assert not is_refusal("The p95 latency limit is 250 ms.")


def test_enforcer_refuses_uncited_unattributable_answer():
    out = enforce_node({"draft": "The CEO's favourite colour is green.", "chunks": [CHUNK], "calc": {}})
    assert out["refused"] and out["answer"] == REFUSAL_TEXT and out["citations"] == []


def test_enforcer_refuses_when_only_citation_is_unauthorised():
    out = enforce_node({"draft": "Leave is 25 days [hr_leave_policy.pdf, p. 1].", "chunks": [CHUNK], "calc": {}})
    assert out["refused"]


def test_enforcer_attributes_uncited_grounded_answer():
    out = enforce_node({"draft": "Production API p95 latency must be <= 250 ms.", "chunks": [CHUNK], "calc": {}})
    assert not out["refused"]
    assert out["citations"] == ["[engineering_sop_v2.pdf, p. 2]"]
    assert out["answer"].endswith("[engineering_sop_v2.pdf, p. 2]")


def test_enforcer_attaches_tool_citation():
    calc = {"status": "ok", "tool": "sql", "code": "SELECT SUM(budget_usd) FROM projects", "rows": [[2375000]],
            "columns": ["s"], "citations": ["[SQLite: projects]"], "tables": ["projects"]}
    out = enforce_node({"draft": "The total is 2,375,000.", "chunks": [], "calc": calc})
    assert not out["refused"] and out["citations"] == ["[SQLite: projects]"]


def test_enforcer_flags_numbers_not_in_sources():
    out = enforce_node({"draft": "Latency must be under 300 ms [engineering_sop_v2.pdf, p. 2].",
                        "chunks": [CHUNK], "calc": {}})
    assert any("300" in w for w in out["warnings"])


def test_chunker_metadata_and_tables_intact():
    table = "| item | cost |\n|---|---|\n" + "\n".join(f"| x{i} | {i} |" for i in range(5))
    blocks = [
        Block(text="2. Office Hours", kind="heading", page_number=1, section_title="2. Office Hours"),
        Block(text="Core hours are 10:00 to 16:00.", page_number=1, section_title="2. Office Hours"),
        Block(text="4. Security", kind="heading", page_number=2, section_title="4. Security"),
        Block(text=table, kind="table", page_number=2, section_title="4. Security"),
        Block(text=table, kind="table", sheet_name="Hardware_BOM", row_range="2-6", section_title="Hardware_BOM"),
    ]
    chunks = chunk_blocks(blocks, source_file="h.pdf", allowed_roles=["public"])
    cites = [c.citation for c in chunks]
    assert cites == ["[h.pdf, p. 1]", "[h.pdf, p. 2]", "[h.pdf, Sheet: Hardware_BOM]"]
    assert table in chunks[1].text  # table kept whole
    assert chunks[0].payload()["allowed_roles"] == ["public"]
    assert chunks[2].row_range == "2-6"


def test_oversized_table_split_repeats_header():
    table = "| item | cost |\n|---|---|\n" + "\n".join(f"| item-{i} | {i} |" for i in range(400))
    chunks = chunk_blocks([Block(text=table, kind="table", page_number=1)], source_file="t.pdf",
                          allowed_roles=["finance"], chunk_tokens=120)
    assert len(chunks) > 1
    assert all(c.text.startswith("| item | cost |\n|---|---|") for c in chunks)
