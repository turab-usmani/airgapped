# Meridian Air-Gapped Intranet Copilot

An offline, CPU-only knowledge and calculation assistant for a fictional engineering firm, **Meridian Systems**.
It ingests PDFs, DOCX, Excel workbooks and SQLite databases, enforces role-based access control (RBAC) **at the
retrieval layer**, answers with strict inline citations, and sends numeric questions to a sandboxed SQL / Python
engine so the model never does mental math.

- **No external API calls at runtime.** The LLM runs in Ollama, embeddings run in FastEmbed (ONNX), and the vector
  store is Qdrant (embedded on disk, or a container on an internal-only Docker network).
- **CPU friendly.** The default model is `qwen2.5:3b`. Embeddings are `BAAI/bge-small-en-v1.5` (dense, 384-d)
  plus `Qdrant/bm25` (sparse). No PyTorch is needed unless you opt into Docling.
- **Inspectable.** The agent is an explicit LangGraph state machine. Every answer carries an execution trace:
  the route, per-node timings, retrieval scores, the executed SQL or Python, and any warnings.

---

## Architecture

```
                         ┌──────────────────────── FastAPI (src/main.py) ────────────────────────┐
  Browser (src/static) ──┤  POST /api/chat   POST /api/ingest   POST /api/ingest/upload   GET /api/health │
  role switcher, trace,  └───────────────┬──────────────────────────────────────────────┬───────┘
  citation drawer                        │                                              │
                                         ▼                                              ▼
                    ┌──────────────── LangGraph agent (src/agent) ───────────┐   Ingestion (src/ingestion)
                    │                                                        │   parse ─► chunk ─► embed ─► upsert
                    │   ┌────────┐  rag_lookup / hybrid   ┌──────────────┐   │   PDF  pypdf | docling
                    │   │ router │───────────────────────►│  retrieve    │   │   DOCX python-docx | docling
                    │   └───┬────┘                        │ dense + BM25 │   │   XLSX openpyxl/pandas ─┐
                    │       │ calculation_sql             │ RRF fusion   │   │                         │
                    │       ▼                             │ RBAC filter  │   │   manifest.json         │
                    │   ┌──────────────┐ no source /      └──────┬───────┘   │   (access tags)         ▼
                    │   │  calculate   │ denied ─► retrieve      │ hybrid    │                  storage/sheets.db
                    │   │ RBAC gate    │◄────────────────────────┘           │                  storage/catalog.json
                    │   │ SQL / Python │                                     │
                    │   │  sandbox     │                                     │
                    │   └──────┬───────┘                                     │
                    │          ▼                                             │
                    │   ┌──────────────┐    ┌───────────────────┐            │
                    │   │  synthesize  │───►│ enforce_citations │──► answer  │
                    │   │ grounded only│    │ strip / attribute │            │
                    │   └──────────────┘    │ / refuse          │            │
                    │                       └───────────────────┘            │
                    └────────┬─────────────────────┬──────────────────┬──────┘
                             ▼                     ▼                  ▼
                    Ollama (qwen2.5:3b)   Qdrant (dense+sparse,  SQLite read-only
                    local HTTP only       payload allowed_roles)  operations.db + sheets.db
```

### Request lifecycle

1. **Router.** Classifies the question as `rag_lookup`, `calculation_sql` or `hybrid`. In Ollama mode it is an
   LLM call constrained by a JSON schema. A deterministic, catalog-aware heuristic is used in mock mode and as
   the fallback. A guardrail sends "calculations" with no matching structured source back to RAG.
2. **Retriever.** One Qdrant `query_points` call fuses a dense prefetch and a BM25 sparse prefetch with
   **Reciprocal Rank Fusion**. The `allowed_roles` payload filter is applied **inside each prefetch and to the
   fused query**, so unauthorized points are never scored. A Python post-filter re-checks every hit as defense in
   depth. Chunks must reach a dense cosine of at least `MIN_RELEVANCE` (default 0.62) and fall within 0.08 of the
   best hit. If nothing passes, the agent refuses.
3. **Calculator.**
   - **RBAC intent gate.** The question is scored against the metadata of *all* tables (names, columns,
     categorical values). If the best match is a table the role cannot read, it refuses. This way a finance
     question is never "answered" from the wrong table, and no restricted names appear in the trace.
   - **Plan.** The LLM writes one SQL query (or restricted Python), seeing only the **authorized** schema. On a
     validation or execution error it retries once with the error message. The fallback is a deterministic
     single-table NL→SQL planner (aggregates, filters from categorical values, group-by, arg-max/min, over-budget
     comparisons). It refuses to guess when an entity cannot be resolved (e.g. "Tokyo").
   - **Execute.** See the sandbox below. The exact rows and the executed code are returned for audit.
4. **Synthesizer.** Writes the answer only from the retrieved chunks and the tool output. Every claim must carry
   a citation copied from the `cite as` field of the context.
5. **Citation enforcer.**
   - Canonicalizes citations (e.g. `page 2` → `p. 2`) and removes any citation that is not in the authorized
     context.
   - Answers with no valid citation are attributed to a chunk with ≥60% term overlap, or else replaced by the
     refusal sentence.
   - Flags numbers that appear in no source.

### Citation formats

| Source | Format |
|---|---|
| PDF / DOCX page | `[engineering_sop_v2.pdf, p. 2]` |
| Excel sheet | `[q3_project_budget.xlsx, Sheet: Hardware_BOM]` |
| SQLite table | `[SQLite: incidents]` |

Refusal (exact): *"I cannot answer this based on the internal documents available to your role."*

### RBAC model

| Role | Readable tiers | Documents | SQL tables |
|---|---|---|---|
| `public` | public | company_handbook.pdf | none |
| `engineering` | public, engineering | + engineering_sop_v2.pdf | projects, incidents |
| `hr` | public, hr | + hr_leave_policy.pdf | none |
| `finance` | public, finance | + q3_project_budget.xlsx | projects, incidents, hardware_bom, department_spend |
| `admin` | all | all | all |

Access tags live in `data/intranet/manifest.json` (`ROLE_ACCESS` in `src/config.py` maps roles to tiers).
Untagged files are skipped and unknown roles get nothing (fail closed). Changing a file's tags changes its content
hash, so the next ingestion re-indexes it.

> **Demo caveat:** the role comes from the request body so the UI can switch roles live. In production, derive it
> server-side from SSO/JWT claims or a trusted reverse-proxy header. Never trust a client-chosen role.

### Sandboxes

**SQL** (`src/agent/sandbox.py`)
1. Static validation: one statement that starts with `SELECT`/`WITH`. Comments and the keywords
   `INSERT/UPDATE/DELETE/DROP/ALTER/CREATE/REPLACE/ATTACH/DETACH/PRAGMA/VACUUM/…` are rejected (string literals
   are ignored when checking).
2. Databases are attached via `mode=ro` URIs, with `PRAGMA query_only=ON`.
3. A **SQLite authorizer** allows only `SELECT`/`READ`/`FUNCTION` on the role's tables, and blocks
   `load_extension`, `readfile` and similar.
4. Progress-handler timeout (5 s), a row limit (200), and constant-only `SELECT`s are rejected, so no answers
   are invented with `SELECT 25`.

**Python**
- AST allow-list: no imports, `while`, `def`, `class` or dunder access, and no `to_csv`, `read_*`, `eval` or
  `query`.
- Curated builtins with no `open`, `eval`, `getattr` or `__import__`. Bounded `range` and exponents.
- Only `pd`, `math` and *copies* of the authorized DataFrames are available.

---

## Quick start (local, no Docker)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1                 # Linux/WSL: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env                      # set LLM_PROVIDER=mock if Ollama is not installed yet
python scripts/generate_data.py             # synthetic intranet pack -> data/intranet/
python -m src.ingestion.ingest              # parse, chunk, embed, index (idempotent)
uvicorn src.main:app --port 8000            # open http://localhost:8000
```

With Ollama (CPU):

```bash
ollama pull qwen2.5:3b          # or qwen3:4b with OLLAMA_THINK=false
# .env: LLM_PROVIDER=ollama  OLLAMA_MODEL=qwen2.5:3b
```

The first ingestion downloads the two FastEmbed models (~70 MB) into `storage/fastembed_cache`. After that,
`HF_HUB_OFFLINE=1` is set automatically, so there is no further hub traffic. On a truly air-gapped host, copy
that folder over from a connected machine.

> Embedded Qdrant (`QDRANT_URL` empty) allows **one process** at a time. While the API is running, re-index with
> `POST /api/ingest` or the UI button instead of the CLI.

## Docker (app + Qdrant + Ollama)

```bash
docker compose --profile setup run --rm model-pull   # once, while online: pulls the LLM into a volume
docker compose up -d --build                         # app on http://localhost:8000
```

- `app`, `qdrant` and `ollama` share an **`internal: true`** network with no egress. Only the app joins the
  `edge` network, which publishes the UI on `127.0.0.1:8000`.
- Embedding models are baked into the image at build time.
- Optional: install `requirements-docling.txt` and set `USE_DOCLING=true` for layout-aware PDF/DOCX table
  parsing. It pulls CPU PyTorch.

## API

| Method | Path | Body | Notes |
|---|---|---|---|
| `POST` | `/api/chat` | `{"question": "...", "role": "engineering"}` | Returns the answer, citations, source payloads and trace |
| `POST` | `/api/ingest` | `{"force": false, "recreate": false}` | Incremental (SHA-256 + ACL + pipeline version) |
| `POST` | `/api/ingest/upload` | multipart: `file`, `allowed_roles=engineering,finance`, `title` | PDF/DOCX/XLSX ≤ 25 MB |
| `GET` | `/api/health` | — | LLM, Qdrant, embeddings, SQL tables |
| `GET` | `/api/sources?role=hr` | — | Documents/tables visible to a role |

## Tests

```bash
pytest          # 103 tests: RBAC filtering, SQL/Python sandbox, citation formatting/enforcement, agent e2e
```

The tests run against an isolated Qdrant collection (`storage/_pytest`) in mock-LLM mode, so they never touch a
running server's index.

## Evaluation

`eval/test_cases.json` holds 18 queries:
- 6 factual RAG queries (correct file cited, plus expected keywords)
- 4 SQL/Excel calculations (exact number)
- 4 RBAC boundary probes (must refuse, and no forbidden source may appear in the citations or sources)
- 4 out-of-scope questions (must refuse)

```bash
python eval/run_eval.py --details               # against the live API at http://127.0.0.1:8000
python eval/run_eval.py --inprocess             # CI: boots the app in-process with the mock LLM
python eval/run_eval.py --json eval/results/latest.json --min-pass 90
```

### Results

**Mock-LLM mode** (deterministic rules, no Ollama). This run checks the pipeline end to end: retrieval, RBAC,
sandbox and citation enforcement. It is **not** a model-quality benchmark, because the rule-based components and
these 18 cases were developed together.

_18 queries · LLM `mock:deterministic-rules` · embeddings `BAAI/bge-small-en-v1.5` + `Qdrant/bm25` · Qdrant embedded · Windows 10, CPU_

| Metric | Score | Passed |
|---|---:|---:|
| Citation Accuracy (%) | 100.0 | 6/6 |
| Calculation Exact-Match (%) | 100.0 | 4/4 |
| RBAC Enforcement (%) | 100.0 | 4/4 |
| Refusal Accuracy (%) | 100.0 | 4/4 |
| **Overall** (%) | **100.0** | **18/18** |
| P50 Latency (s) | 0.04 | — |
| P95 Latency (s) | 0.06 | — |

**Ollama mode.** This run used the real local model.

_18 queries · LLM `ollama:qwen2.5:3b` (Q4_K_M) · `CPU_THREADS=2`, `RETRIEVAL_TOP_K=3` · Intel Xeon E3-1220 (2011, AVX only), 12 GB RAM · Qdrant embedded · 2026-11-29_

| Metric | Score | Passed |
|---|---:|---:|
| Citation Accuracy (%) | 100.0 | 6/6 |
| Calculation Exact-Match (%) | 100.0 | 4/4 |
| RBAC Enforcement (%) | 100.0 | 4/4 |
| Refusal Accuracy (%) | 100.0 | 4/4 |
| **Overall** (%) | **100.0** | **18/18** |
| P50 Latency (s) | 32.02 | — |
| P95 Latency (s) | 69.11 | — |

Notes on this run:
- **SQL authorship.** The model wrote the SQL itself for 3 of the 4 calculations. For `calc-02` its SQL failed
  twice, and the deterministic fallback planner produced the correct query.
- **Routing.** The model sent `rbac-02` to document retrieval instead of the calculator. It was still refused
  correctly, because the finance spreadsheet's chunks are filtered out for Engineering.
- **Latency.** Answered questions took 30–77 s, almost all of it model time on this old CPU. Refusals took
  7–12 s, because no answer is generated.
- **A bug this run found.** The model copied an internal context label (`[T1]`) into one answer. Such labels are
  now stripped by the citation enforcer. The scores above were recorded before that fix.

RBAC enforcement does not depend on the model: unauthorized chunks and tables never reach it.

## Repository layout

```
src/
  main.py                FastAPI app + static UI
  config.py              Pydantic settings, role → tier map, refusal text
  citations.py           citation format / parse / enforce
  ingestion/             parsers (pypdf | python-docx | openpyxl | docling), chunker, FastEmbed, Qdrant indexer,
                         structured catalog (SQLite + Excel → sheets.db), ingest CLI
  agent/                 LangGraph graph, state, router, retriever, planner, sandbox, calculator, synthesizer, LLM client
  static/                index.html, styles.css, app.js (no build step)
scripts/generate_data.py deterministic Meridian Systems intranet pack
eval/                    test_cases.json, run_eval.py
tests/                   pytest suite
```

## Configuration (`.env`)

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | `ollama` or `mock` |
| `OLLAMA_MODEL` | `qwen2.5:3b` | any local Ollama model |
| `OLLAMA_THINK` | unset | set `false` for qwen3 reasoning models |
| `QDRANT_URL` | empty | empty means embedded storage at `QDRANT_PATH` |
| `MIN_RELEVANCE` | `0.62` | dense-cosine gate. Answerable questions scored 0.64–0.75 and out-of-scope ones ≤ 0.615 on this corpus. Re-calibrate for your own corpus |
| `RETRIEVAL_TOP_K` / `PREFETCH_K` | `5` / `24` | context size / candidates per prefetch |
| `CHUNK_TOKENS` / `CHUNK_OVERLAP_TOKENS` | `500` / `80` | structure-aware chunk budget |
| `USE_DOCLING` | `false` | layout-aware parsing (needs `requirements-docling.txt`) |
| `CPU_THREADS` | unset (all cores) | cap the cores used by Ollama inference and the embedding models, e.g. `2` to reduce heat on small machines |

## Known limitations

- Token counts are approximated (words × 1.3) to avoid a tokenizer dependency.
- The deterministic planner handles single-table questions. Joins rely on the LLM planner.
- The Python sandbox is in-process with AST checks. Use OS-level isolation (seccomp, gVisor, a separate container)
  for hostile multi-tenant use.
- DOCX page numbers are estimated from explicit page breaks.
