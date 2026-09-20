"""Sandboxed execution for the calculation agent.

SQL  — layered defence:
  1. static validation: one statement, must start with SELECT/WITH, write/DDL/PRAGMA keywords rejected;
  2. databases attached with `mode=ro` URIs and `PRAGMA query_only=ON`;
  3. a SQLite authorizer that only permits SELECT/READ/FUNCTION on tables the caller's role may read;
  4. progress-handler timeout and row limit.

Python — AST allow-list (no imports, no dunder access, no I/O methods, no while-loops), a curated builtins
namespace with no `open`/`eval`/`__import__`, and only pandas/math plus copies of the authorised DataFrames.
"""
from __future__ import annotations

import ast
import math
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd


class SandboxError(Exception):
    """Raised when code is rejected by the sandbox or fails while executing."""


# ============================================================================ SQL
FORBIDDEN_SQL = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|upsert|merge|attach|detach|pragma|vacuum|reindex|analyze|"
    r"truncate|grant|revoke|begin|commit|rollback|savepoint|release|load_extension|writefile|readfile|edit)\b",
    re.I,
)
_STRING_LIT = re.compile(r"'(?:[^']|'')*'")
_IDENT_LIT = re.compile(r'"(?:[^"]|"")*"')
_BLOCKED_FUNCS = {"load_extension", "readfile", "writefile", "edit", "fts3_tokenizer", "sqlite_offset"}


def _strip_literals(sql: str) -> str:
    return _IDENT_LIT.sub('""', _STRING_LIT.sub("''", sql))


def validate_sql(sql: str) -> str:
    """Return a cleaned single SELECT statement or raise SandboxError."""
    if not sql or not sql.strip():
        raise SandboxError("empty query")
    s = sql.strip().strip("`")
    s = re.sub(r"^```(?:sql)?|```$", "", s, flags=re.I).strip()
    if "--" in _strip_literals(s) or "/*" in _strip_literals(s):
        raise SandboxError("SQL comments are not allowed")
    s = s.rstrip().rstrip(";").rstrip()
    bare = _strip_literals(s)
    if ";" in bare:
        raise SandboxError("only a single statement is allowed")
    if not re.match(r"^\s*(select|with)\b", bare, re.I):
        raise SandboxError("only read-only SELECT queries are allowed")
    if m := FORBIDDEN_SQL.search(bare):
        raise SandboxError(f"forbidden keyword: {m.group(1).upper()}")
    return s


@dataclass
class SQLResult:
    sql: str
    columns: list[str]
    rows: list[list[Any]]
    tables_read: list[str]
    truncated: bool = False
    ms: float = 0.0


def run_sql(sql: str, *, allowed_tables: dict[str, str], databases: dict[str, str], row_limit: int = 200,
            timeout_s: float = 5.0) -> SQLResult:
    """Execute `sql` read-only.

    allowed_tables: {table_name: db_alias} the caller may read.
    databases:      {db_alias: filesystem path}.
    """
    clean = validate_sql(sql)
    needed = {alias for alias in allowed_tables.values()}
    con = sqlite3.connect("file:sandbox?mode=memory&cache=private", uri=True, check_same_thread=False)
    read: set[str] = set()
    try:
        for alias in sorted(needed):
            path = Path(databases[alias])
            con.execute("ATTACH DATABASE ? AS " + re.sub(r"\W", "", alias), (path.resolve().as_uri() + "?mode=ro",))
        con.execute("PRAGMA query_only = ON")

        def authorizer(action, arg1, arg2, dbname, _src):
            if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE):
                return sqlite3.SQLITE_OK
            if action == sqlite3.SQLITE_READ:
                # SQLite reports dbname=None for unqualified names; catalog table names are globally unique and
                # only databases holding at least one permitted table are attached.
                if arg1 in allowed_tables and dbname in (None, "", allowed_tables[arg1]):
                    read.add(arg1)
                    return sqlite3.SQLITE_OK
                return sqlite3.SQLITE_DENY
            if action == sqlite3.SQLITE_FUNCTION:
                return sqlite3.SQLITE_DENY if (arg2 or "").lower() in _BLOCKED_FUNCS else sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY

        con.set_authorizer(authorizer)
        deadline = time.perf_counter() + timeout_s
        con.set_progress_handler(lambda: 1 if time.perf_counter() > deadline else 0, 2000)
        t0 = time.perf_counter()
        try:
            cur = con.execute(clean)
            rows = cur.fetchmany(row_limit + 1)
        except sqlite3.DatabaseError as exc:
            msg = str(exc)
            if "not authorized" in msg or "prohibited" in msg:
                raise SandboxError("query touches a table or operation not permitted for this role") from exc
            if "interrupted" in msg:
                raise SandboxError(f"query exceeded the {timeout_s}s time limit") from exc
            raise SandboxError(f"SQL error: {msg}") from exc
        cols = [d[0] for d in cur.description or []]
        if not read:
            raise SandboxError("query must read from at least one catalog table (constant-only SELECTs are rejected)")
        return SQLResult(sql=clean, columns=cols, rows=[list(r) for r in rows[:row_limit]],
                         tables_read=sorted(read), truncated=len(rows) > row_limit,
                         ms=round((time.perf_counter() - t0) * 1000, 2))
    finally:
        con.close()


# ============================================================================ Python
_ALLOWED_NODES = (
    ast.Module, ast.Expr, ast.Assign, ast.AugAssign, ast.Name, ast.Load, ast.Store, ast.Constant, ast.BinOp,
    ast.UnaryOp, ast.BoolOp, ast.Compare, ast.Call, ast.keyword, ast.Attribute, ast.Subscript, ast.Slice,
    ast.List, ast.Tuple, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp,
    ast.comprehension, ast.IfExp, ast.If, ast.For, ast.Lambda, ast.arguments, ast.arg, ast.JoinedStr,
    ast.FormattedValue, ast.Starred,
    ast.operator, ast.unaryop, ast.boolop, ast.cmpop, ast.expr_context,
)
_BLOCKED_NAMES = {
    "eval", "exec", "compile", "open", "input", "__import__", "globals", "locals", "vars", "getattr", "setattr",
    "delattr", "hasattr", "breakpoint", "exit", "quit", "help", "dir", "type", "object", "memoryview", "super",
    "os", "sys", "subprocess", "shutil", "pathlib", "importlib", "builtins", "socket", "classmethod", "staticmethod",
}
_SAFE_TO = {"to_dict", "to_list", "to_numpy", "to_frame", "to_string", "to_period", "to_timestamp"}
_BLOCKED_ATTRS = {"eval", "query", "read", "write", "load", "dump", "system", "popen", "spawn", "fork", "remove",
                  "unlink", "rmdir", "mkdir", "chmod", "rename", "style", "plot", "hist", "boxplot", "save"}
MAX_RANGE = 1_000_000


def _safe_range(*args):
    r = range(*args)
    if len(r) > MAX_RANGE:
        raise SandboxError(f"range() larger than {MAX_RANGE:,} is not allowed")
    return r


def _safe_pow(a, b, *mod):
    if isinstance(b, (int, float)) and abs(b) > 1000:
        raise SandboxError("exponent too large")
    return pow(a, b, *mod)


SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict, "divmod": divmod, "enumerate": enumerate,
    "filter": filter, "float": float, "int": int, "len": len, "list": list, "map": map, "max": max, "min": min,
    "pow": _safe_pow, "range": _safe_range, "round": round, "set": set, "sorted": sorted, "str": str, "sum": sum,
    "tuple": tuple, "zip": zip, "isinstance": isinstance, "reversed": reversed,
    "True": True, "False": False, "None": None,
}


def validate_python(code: str) -> ast.Module:
    code = re.sub(r"^```(?:python|py)?|```$", "", (code or "").strip(), flags=re.I).strip()
    if not code:
        raise SandboxError("empty code")
    if len(code) > 4000:
        raise SandboxError("code too long")
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise SandboxError(f"syntax error: {exc.msg} (line {exc.lineno})") from exc
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise SandboxError(f"construct not allowed: {type(node).__name__}")
        if isinstance(node, ast.Name) and (node.id.startswith("_") or node.id in _BLOCKED_NAMES):
            raise SandboxError(f"name not allowed: {node.id}")
        if isinstance(node, ast.Attribute):
            a = node.attr
            if a.startswith("_") or a in _BLOCKED_ATTRS or a.startswith("read_") or \
                    (a.startswith("to_") and a not in _SAFE_TO):
                raise SandboxError(f"attribute not allowed: .{a}")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if not (isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float))
                    and abs(node.right.value) <= 1000):
                raise SandboxError("only constant exponents <= 1000 are allowed")
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) > 1000:
            raise SandboxError("string literal too long")
    return tree


def to_jsonable(v: Any, max_rows: int = 50) -> Any:
    import numpy as np

    if isinstance(v, pd.DataFrame):
        return {"columns": [str(c) for c in v.columns],
                "rows": [[to_jsonable(x) for x in r] for r in v.head(max_rows).itertuples(index=False)]}
    if isinstance(v, pd.Series):
        return {str(k): to_jsonable(x) for k, x in v.head(max_rows).items()}
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    if isinstance(v, (list, tuple)):
        return [to_jsonable(x) for x in v[:max_rows]]
    if isinstance(v, dict):
        return {str(k): to_jsonable(x) for k, x in list(v.items())[:max_rows]}
    if isinstance(v, (int, float, str, bool)) or v is None:
        return v
    return str(v)


@dataclass
class PyResult:
    code: str
    result: Any
    tables_used: list[str] = field(default_factory=list)
    ms: float = 0.0


def run_python(code: str, tables: dict[str, pd.DataFrame] | None = None) -> PyResult:
    """Evaluate `code`; the value of `result` (or of the final expression) is returned."""
    tree = validate_python(code)
    tables = {k: v.copy() for k, v in (tables or {}).items()}
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last = tree.body[-1]
        tree.body[-1] = ast.copy_location(
            ast.Assign(targets=[ast.Name(id="result", ctx=ast.Store())], value=last.value), last)
        ast.fix_missing_locations(tree)
    ns: dict[str, Any] = {"__builtins__": SAFE_BUILTINS, "pd": pd, "math": math, "tables": tables, **tables}
    used = sorted(t for t in tables if re.search(rf"\b{re.escape(t)}\b", code))
    t0 = time.perf_counter()
    try:
        exec(compile(tree, "<sandbox>", "exec"), ns)  # noqa: S102 — AST-validated, restricted namespace
    except SandboxError:
        raise
    except Exception as exc:
        raise SandboxError(f"{type(exc).__name__}: {exc}") from exc
    if "result" not in ns:
        raise SandboxError("code must assign a variable named `result` or end with an expression")
    return PyResult(code=ast.unparse(tree), result=to_jsonable(ns["result"]), tables_used=used,
                    ms=round((time.perf_counter() - t0) * 1000, 2))
