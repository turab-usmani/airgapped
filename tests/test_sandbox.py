"""Read-only SQL sandbox and restricted Python sandbox."""
from __future__ import annotations

import hashlib
import sqlite3

import pandas as pd
import pytest

from src.agent.sandbox import SandboxError, run_python, run_sql, validate_sql


@pytest.fixture()
def db(tmp_path):
    p = tmp_path / "ops.db"
    con = sqlite3.connect(p)
    con.executescript("""
        CREATE TABLE projects (id INTEGER PRIMARY KEY, name TEXT, budget_usd REAL, status TEXT);
        INSERT INTO projects VALUES (1,'Atlas',100,'Active'),(2,'Drop Zone',250.5,'Active'),(3,'Ion',75,'On Hold');
        CREATE TABLE secrets (id INTEGER, salary REAL);
        INSERT INTO secrets VALUES (1, 99999);
    """)
    con.commit()
    con.close()
    return p


def _hash(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _run(sql, db, tables=("projects",)):
    return run_sql(sql, allowed_tables={t: "ops" for t in tables}, databases={"ops": str(db)})


@pytest.mark.parametrize("sql", [
    "INSERT INTO projects VALUES (9,'x',1,'Active')",
    "UPDATE projects SET budget_usd = 0",
    "DELETE FROM projects",
    "DROP TABLE projects",
    "PRAGMA table_info(projects)",
    "ATTACH DATABASE 'x.db' AS x",
    "CREATE TABLE t (a)",
    "ALTER TABLE projects ADD COLUMN x",
    "REPLACE INTO projects VALUES (1,'a',1,'b')",
    "VACUUM",
    "SELECT 1; DROP TABLE projects",
    "SELECT * FROM projects -- comment",
    "SELECT * FROM projects /* c */",
    "WITH x AS (SELECT 1) DELETE FROM projects",
    "SELECT load_extension('evil')",
    "",
])
def test_rejects_non_select(sql):
    with pytest.raises(SandboxError):
        validate_sql(sql)


@pytest.mark.parametrize("sql", [
    "SELECT * FROM projects",
    "  select count(*) from projects;  ",
    "WITH a AS (SELECT budget_usd FROM projects) SELECT SUM(budget_usd) FROM a",
    "SELECT name FROM projects WHERE name = 'Drop Zone'",  # keyword inside a literal is fine
])
def test_accepts_select(sql):
    assert validate_sql(sql)


def test_exact_results_and_db_untouched(db):
    before = _hash(db)
    r = _run("SELECT ROUND(SUM(budget_usd), 2) AS total FROM projects WHERE status = 'Active'", db)
    assert r.columns == ["total"] and r.rows == [[350.5]] and r.tables_read == ["projects"]
    for bad in ("DELETE FROM projects", "UPDATE projects SET name='x'", "DROP TABLE projects"):
        with pytest.raises(SandboxError):
            _run(bad, db)
    assert _hash(db) == before


def test_authorizer_blocks_other_tables(db):
    with pytest.raises(SandboxError, match="not permitted"):
        _run("SELECT salary FROM secrets", db)
    with pytest.raises(SandboxError):
        _run("SELECT name FROM projects UNION SELECT salary FROM secrets", db)
    with pytest.raises(SandboxError):
        _run("SELECT name FROM sqlite_master", db)


def test_constant_only_select_rejected(db):
    with pytest.raises(SandboxError, match="at least one catalog table"):
        _run("SELECT 25 AS days", db)


def test_row_limit(db):
    r = run_sql("SELECT * FROM projects", allowed_tables={"projects": "ops"}, databases={"ops": str(db)}, row_limit=2)
    assert len(r.rows) == 2 and r.truncated


def test_timeout(db):
    slow = ("WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) "
            "SELECT MAX(x) FROM c, projects")
    with pytest.raises(SandboxError, match="time limit"):
        run_sql(slow, allowed_tables={"projects": "ops"}, databases={"ops": str(db)}, timeout_s=0.3)


# ----------------------------------------------------------------------------- python
FRAMES = {"hardware_bom": pd.DataFrame({"unit_cost_usd": [10.0, 2.5], "quantity": [3, 4]})}


def test_python_arithmetic_and_pandas():
    assert run_python("12 * 9800 + 15 / 100 * 4250").result == 118237.5
    r = run_python("result = (hardware_bom.unit_cost_usd * hardware_bom.quantity).sum()", FRAMES)
    assert r.result == 40.0 and r.tables_used == ["hardware_bom"]
    assert run_python("round(math.sqrt(16) + sum([1, 2]), 2)").result == 7


@pytest.mark.parametrize("code", [
    "import os",
    "from os import system",
    "__import__('os').system('echo hi')",
    "open('x.txt', 'w').write('x')",
    "eval('1+1')",
    "exec('x=1')",
    "().__class__.__base__.__subclasses__()",
    "hardware_bom.to_csv('out.csv')",
    "hardware_bom.to_pickle('out.pkl')",
    "pd.read_csv('/etc/passwd')",
    "hardware_bom.query('quantity > 1')",
    "while True: pass",
    "def f(): return 1",
    "class A: pass",
    "getattr(pd, 'read_csv')",
    "9 ** 9 ** 9",
    "list(range(10**9))",
])
def test_python_rejects_dangerous_code(code):
    with pytest.raises(SandboxError):
        run_python(code, FRAMES)


def test_python_namespace_has_no_builtins_escape():
    with pytest.raises(SandboxError):
        run_python("result = globals()")
    with pytest.raises(SandboxError):
        run_python("result = os")
