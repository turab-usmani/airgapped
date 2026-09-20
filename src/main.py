"""FastAPI app: chat / ingest / health endpoints + the static single-page UI."""
from __future__ import annotations

import logging
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.agent.graph import run_query
from src.agent.llm import get_llm
from src.config import ROLE_ACCESS, ROLES, TIERS, accessible_tiers, get_settings
from src.ingestion import embeddings, indexer
from src.ingestion.catalog import load_catalog
from src.ingestion.ingest import ingest_all, ingest_upload, load_manifest
from src.ingestion.parsers import SUPPORTED_EXTS

log = logging.getLogger("app")
STATIC = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    for attempt in range(15):  # Qdrant server may still be starting under docker compose
        try:
            indexer.count()
            break
        except Exception as exc:
            log.info("waiting for Qdrant (%s/15): %s", attempt + 1, exc)
            time.sleep(2)
    try:
        embeddings.warmup()
        if indexer.count() == 0 or not get_settings().path(get_settings().catalog_path).exists():
            log.info("empty index — running initial ingestion")
            ingest_all()
    except Exception:
        log.exception("startup warmup/ingestion failed; /api/ingest can be retried")
    yield


app = FastAPI(title="Meridian Air-Gapped Intranet Copilot", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    role: str = Field(default="public")


class IngestRequest(BaseModel):
    force: bool = False
    recreate: bool = False


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health() -> dict:
    s = get_settings()
    try:
        chunks = indexer.count()
        qdrant = {"ok": True, "mode": "server" if s.qdrant_url else "embedded", "chunks": chunks,
                  "collection": s.qdrant_collection}
    except Exception as exc:
        qdrant = {"ok": False, "detail": str(exc)}
    tables = load_catalog().get("tables", {})
    llm = get_llm().health()
    return {
        "status": "ok" if qdrant["ok"] and llm["ok"] else "degraded",
        "llm": llm, "qdrant": qdrant,
        "embeddings": {"dense": s.dense_model, "sparse": s.sparse_model},
        "sql_tables": sorted(tables),
        "offline": True,
    }


@app.get("/api/roles")
def roles() -> dict:
    return {"roles": list(ROLES), "tiers": list(TIERS), "access": {r: list(t) for r, t in ROLE_ACCESS.items()}}


@app.post("/api/chat")
def chat(req: ChatRequest) -> dict:
    if req.role.strip().lower() not in ROLES:
        raise HTTPException(400, f"unknown role {req.role!r}; expected one of {list(ROLES)}")
    return run_query(req.question, req.role)


@app.get("/api/sources")
def sources(role: str = "public") -> dict:
    """Documents and tables visible to `role` (names only for what the role can read)."""
    tiers = set(accessible_tiers(role))
    docs = [{"file": name, "title": m.get("title", ""), "allowed_roles": m["allowed_roles"]}
            for name, m in load_manifest()["documents"].items() if tiers & set(m["allowed_roles"])]
    tables = [{"table": t, "citation": m["citation"], "rows": m["row_count"], "allowed_roles": m["allowed_roles"]}
              for t, m in load_catalog().get("tables", {}).items() if tiers & set(m["allowed_roles"])]
    return {"role": role, "tiers": sorted(tiers), "documents": docs, "tables": tables}


@app.post("/api/ingest")
def ingest(req: IngestRequest | None = None) -> dict:
    req = req or IngestRequest()
    return ingest_all(force=req.force, recreate=req.recreate)


_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


@app.post("/api/ingest/upload")
async def upload(file: UploadFile = File(...), allowed_roles: str = Form(...), title: str = Form("")) -> dict:
    s = get_settings()
    name = _SAFE_NAME.sub("_", Path(file.filename or "").name).strip("._")
    ext = Path(name).suffix.lower()
    if not name or ext not in SUPPORTED_EXTS:
        raise HTTPException(400, f"unsupported file type; allowed: {', '.join(SUPPORTED_EXTS)}")
    roles_list = [r for r in re.split(r"[,\s]+", allowed_roles.lower()) if r]
    if not roles_list or any(r not in TIERS for r in roles_list):
        raise HTTPException(400, f"allowed_roles must be a comma-separated subset of {list(TIERS)}")
    manifest = load_manifest()
    existing = manifest["documents"].get(name)
    if existing and "path" not in existing:
        raise HTTPException(409, f"{name} is a built-in document; rename the upload")
    data = await file.read(s.max_upload_mb * 1024 * 1024 + 1)
    if len(data) > s.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"file exceeds {s.max_upload_mb} MB")
    s.upload_path.mkdir(parents=True, exist_ok=True)
    dest = s.upload_path / name
    dest.write_bytes(data)
    try:
        report = ingest_upload(dest, roles_list, title)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    mine = next((r for r in report["results"] if r["file"] == name), None)
    return {"file": name, "allowed_roles": sorted(set(roles_list)), "result": mine, "report": report}
