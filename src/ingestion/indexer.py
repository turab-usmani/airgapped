"""Qdrant collection management: hybrid (dense + BM25 sparse) vectors, RBAC payload indexes, idempotent upserts."""
from __future__ import annotations

import atexit
import logging
import threading
import uuid
import warnings
from functools import lru_cache

from qdrant_client import QdrantClient, models

from src.config import get_settings
from src.ingestion import embeddings
from src.ingestion.chunker import Chunk

log = logging.getLogger(__name__)

DENSE = "dense"
SPARSE = "bm25"
_NS = uuid.UUID("6f1c3b1e-6a51-4c55-9a8e-6d6f72696469")
_create_lock = threading.Lock()


@lru_cache
def get_client() -> QdrantClient:
    s = get_settings()
    if s.qdrant_url:
        return QdrantClient(url=s.qdrant_url, timeout=30)
    path = s.path(s.qdrant_path)
    path.mkdir(parents=True, exist_ok=True)
    client = QdrantClient(path=str(path))
    atexit.register(client.close)  # release the embedded-storage lock cleanly
    return client


def collection_name() -> str:
    return get_settings().qdrant_collection


def ensure_collection(recreate: bool = False) -> None:
    client, name = get_client(), collection_name()
    with _create_lock:
        exists = client.collection_exists(name)
        if exists and recreate:
            client.delete_collection(name)
            exists = False
        if exists:
            return
        client.create_collection(
            collection_name=name,
            vectors_config={DENSE: models.VectorParams(size=embeddings.dense_dim(), distance=models.Distance.COSINE)},
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        for field in ("allowed_roles", "source_file"):
            with warnings.catch_warnings():  # embedded mode warns that payload indexes are a no-op
                warnings.simplefilter("ignore")
                client.create_payload_index(name, field_name=field, field_schema=models.PayloadSchemaType.KEYWORD)
        log.info("created collection %s", name)


def _point_id(chunk: Chunk) -> str:
    return str(uuid.uuid5(_NS, f"{chunk.source_file}|{chunk.chunk_index}|{chunk.content_hash}"))


def source_filter(source_file: str) -> models.Filter:
    return models.Filter(must=[models.FieldCondition(key="source_file", match=models.MatchValue(value=source_file))])


def indexed_hash(source_file: str) -> str | None:
    pts, _ = get_client().scroll(collection_name(), scroll_filter=source_filter(source_file), limit=1,
                                 with_payload=["file_hash"], with_vectors=False)
    return pts[0].payload.get("file_hash") if pts else None


def delete_source(source_file: str) -> None:
    get_client().delete(collection_name(), points_selector=models.FilterSelector(filter=source_filter(source_file)))


def indexed_sources() -> dict[str, dict]:
    """{source_file: {"chunks": n, "allowed_roles": [...]}} across the collection."""
    out: dict[str, dict] = {}
    offset = None
    while True:
        pts, offset = get_client().scroll(collection_name(), limit=256, offset=offset,
                                          with_payload=["source_file", "allowed_roles"], with_vectors=False)
        for p in pts:
            d = out.setdefault(p.payload["source_file"], {"chunks": 0, "allowed_roles": p.payload["allowed_roles"]})
            d["chunks"] += 1
        if offset is None:
            return out


def upsert_chunks(chunks: list[Chunk], file_hash: str) -> int:
    if not chunks:
        return 0
    texts = [c.embed_text for c in chunks]
    dense = embeddings.embed_dense_docs(texts)
    sparse = embeddings.embed_sparse_docs(texts)
    points = [
        models.PointStruct(
            id=_point_id(c),
            vector={DENSE: d, SPARSE: models.SparseVector(indices=si, values=sv)},
            payload={**c.payload(), "file_hash": file_hash},
        )
        for c, d, (si, sv) in zip(chunks, dense, sparse)
    ]
    get_client().upsert(collection_name(), points=points, wait=True)
    return len(points)


def count() -> int:
    client = get_client()
    if not client.collection_exists(collection_name()):
        return 0
    return client.count(collection_name(), exact=True).count
