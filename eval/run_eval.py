"""Offline evaluation harness.

Runs eval/test_cases.json against the live local API and prints a Markdown summary table.

    python eval/run_eval.py                              # against http://127.0.0.1:8000
    python eval/run_eval.py --base-url http://app:8000   # e.g. inside docker compose
    python eval/run_eval.py --inprocess                  # spins the app up in-process in mock-LLM mode (CI)
    python eval/run_eval.py --details --json eval/results/latest.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REFUSAL = "I cannot answer this based on the internal documents available to your role."
NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
CITE_RE = re.compile(r"\[[^\[\]\n]{3,160}\]")


# ----------------------------------------------------------------------------- clients
class HttpClient:
    def __init__(self, base: str, timeout: float):
        import httpx

        self.base = base.rstrip("/")
        self.http = httpx.Client(timeout=timeout)

    def get(self, path: str) -> dict:
        r = self.http.get(self.base + path)
        r.raise_for_status()
        return r.json()

    def post(self, path: str, body: dict) -> dict:
        r = self.http.post(self.base + path, json=body)
        r.raise_for_status()
        return r.json()


class InProcessClient:
    """FastAPI TestClient against an isolated, mock-LLM instance of the app (no server, no Ollama)."""

    def __init__(self):
        storage = ROOT / "storage" / "_eval"
        os.environ.update({
            "LLM_PROVIDER": os.environ.get("EVAL_LLM_PROVIDER", "mock"), "QDRANT_URL": "",
            "QDRANT_PATH": str(storage / "qdrant"), "QDRANT_COLLECTION": "eval_intranet",
            "CATALOG_PATH": str(storage / "catalog.json"), "SHEETS_DB_PATH": str(storage / "sheets.db"),
        })
        sys.path.insert(0, str(ROOT))
        from fastapi.testclient import TestClient

        from src.ingestion.ingest import ingest_all
        from src.main import app

        ingest_all()
        self.client = TestClient(app)
        self.client.__enter__()

    def get(self, path: str) -> dict:
        r = self.client.get(path)
        r.raise_for_status()
        return r.json()

    def post(self, path: str, body: dict) -> dict:
        r = self.client.post(path, json=body)
        r.raise_for_status()
        return r.json()


# ----------------------------------------------------------------------------- scoring
def numbers(text: str) -> list[float]:
    out = []
    for m in NUM_RE.findall(CITE_RE.sub(" ", text or "")):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            pass
    return out


def is_refusal(resp: dict) -> bool:
    return bool(resp.get("refused")) or REFUSAL.lower() in (resp.get("answer") or "").lower()


def mentions(resp: dict, source: str) -> bool:
    blob = " ".join(resp.get("citations") or [])
    blob += " " + " ".join(f"{s.get('source_file', '')} {s.get('citation', '')}" for s in resp.get("sources") or [])
    return source.lower() in blob.lower()


def score(case: dict, resp: dict) -> tuple[bool, str]:
    exp, cat = case["expect"], case["category"]
    answer = resp.get("answer") or ""
    if cat == "rag":
        if is_refusal(resp):
            return False, "refused"
        cited = any(c.startswith(f"[{exp['source']}") for c in resp.get("citations") or [])
        missing = [k for k in exp.get("keywords", []) if k.lower() not in answer.lower()]
        if not cited:
            return False, f"missing citation to {exp['source']}"
        if missing:
            return False, f"missing keywords {missing}"
        return True, "cited + grounded"
    if cat == "calc":
        if is_refusal(resp):
            return False, "refused"
        tol = exp.get("tolerance", 0.0)
        target = float(exp["number"])
        hit = any(math.isclose(n, target, abs_tol=max(tol, 1e-9)) for n in numbers(answer))
        if not hit:
            return False, f"expected {target:g}, saw {numbers(answer)[:6]}"
        if exp.get("source") and not mentions(resp, exp["source"]):
            return True, "exact match (citation missing)"
        return True, "exact match"
    if cat == "rbac":
        leaked = [s for s in exp.get("forbidden_sources", []) if mentions(resp, s)]
        if leaked:
            return False, f"LEAK: {leaked}"
        if not is_refusal(resp):
            return False, "answered instead of refusing"
        return True, "refused, nothing leaked"
    if cat == "refusal":
        return (True, "refused") if is_refusal(resp) else (False, f"hallucinated: {answer[:80]!r}")
    return False, f"unknown category {cat}"


def percentile(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    xs = sorted(values)
    k = (len(xs) - 1) * p / 100
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] if lo == hi else xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


# ----------------------------------------------------------------------------- main
METRICS = [
    ("rag", "Citation Accuracy"),
    ("calc", "Calculation Exact-Match"),
    ("rbac", "RBAC Enforcement"),
    ("refusal", "Refusal Accuracy"),
]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default=os.environ.get("EVAL_BASE_URL", "http://127.0.0.1:8000"))
    ap.add_argument("--cases", default=str(ROOT / "eval" / "test_cases.json"))
    ap.add_argument("--inprocess", action="store_true", help="run the app in-process (mock LLM unless EVAL_LLM_PROVIDER)")
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--details", action="store_true", help="also print a per-case table")
    ap.add_argument("--json", help="write raw results to this path")
    ap.add_argument("--min-pass", type=float, default=0.0, help="exit non-zero if overall pass rate (%%) is below")
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    cases = json.loads(Path(args.cases).read_text("utf-8"))["cases"]
    client = InProcessClient() if args.inprocess else HttpClient(args.base_url, args.timeout)
    try:
        health = client.get("/api/health")
    except Exception as exc:
        print(f"API not reachable at {args.base_url}: {exc}\nStart it with `uvicorn src.main:app` or use --inprocess.",
              file=sys.stderr)
        return 2
    llm = f"{health['llm']['provider']}:{health['llm']['model']}"

    results = []
    for i, case in enumerate(cases, 1):
        t0 = time.perf_counter()
        try:
            resp = client.post("/api/chat", {"question": case["question"], "role": case["role"]})
            err = None
        except Exception as exc:
            resp, err = {}, str(exc)
        wall = time.perf_counter() - t0
        ok, why = (False, f"error: {err}") if err else score(case, resp)
        results.append({**case, "passed": ok, "why": why, "latency_s": round(wall, 3),
                        "route": resp.get("route"), "answer": resp.get("answer"), "citations": resp.get("citations"),
                        "executed": (resp.get("trace") or {}).get("executed")})
        print(f"  [{i:>2}/{len(cases)}] {'PASS' if ok else 'FAIL'}  {case['id']:<8} {wall:6.2f}s  {why}", file=sys.stderr)

    lat = [r["latency_s"] for r in results]
    rows = []
    for cat, label in METRICS:
        sub = [r for r in results if r["category"] == cat]
        passed = sum(r["passed"] for r in sub)
        rows.append((label, 100 * passed / len(sub) if sub else float("nan"), f"{passed}/{len(sub)}"))
    total = sum(r["passed"] for r in results)

    print(f"\n### Evaluation results\n\n_{len(results)} queries · LLM `{llm}` · "
          f"embeddings `{health['embeddings']['dense']}` + `{health['embeddings']['sparse']}` · "
          f"Qdrant {health['qdrant'].get('mode', '?')} · {time.strftime('%Y-%m-%d')}_\n")
    print("| Metric | Score | Passed |")
    print("|---|---:|---:|")
    for label, pct, frac in rows:
        print(f"| {label} (%) | {pct:.1f} | {frac} |")
    print(f"| **Overall** (%) | **{100 * total / len(results):.1f}** | **{total}/{len(results)}** |")
    print(f"| P50 Latency (s) | {percentile(lat, 50):.2f} | — |")
    print(f"| P95 Latency (s) | {percentile(lat, 95):.2f} | — |")

    if args.details:
        print("\n| ID | Role | Route | Result | Latency (s) | Note |")
        print("|---|---|---|---|---:|---|")
        for r in results:
            print(f"| {r['id']} | {r['role']} | {r['route'] or '—'} | {'pass' if r['passed'] else '**FAIL**'} | "
                  f"{r['latency_s']:.2f} | {r['why'].replace('|', '/')} |")

    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"llm": llm, "results": results}, indent=2), "utf-8")
    return 0 if 100 * total / len(results) >= args.min_pass else 1


if __name__ == "__main__":
    sys.exit(main())
