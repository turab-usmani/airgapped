"""RBAC-filtered hybrid retriever (dense + BM25 sparse, fused with Reciprocal Rank Fusion inside Qdrant).

RBAC is enforced twice:
  1. a Qdrant payload filter on `allowed_roles` applied to *each* prefetch and to the fused query, so
     unauthorised points are never scored or returned;
  2. a defence-in-depth post-check in Python that drops (and reports) anything that slipped through.
"""
from __future__ import annotations

import logging

from qdrant_client import models

from src.agent.state import AgentState
from src.config import get_settings
from src.ingestion import embeddings, indexer

log = logging.getLogger(__name__)
RELATIVE_WINDOW = 0.08  # keep chunks within this dense-cosine distance of the best hit


def rbac_filter(tiers: list[str]) -> models.Filter:
    return models.Filter(must=[models.FieldCondition(key="allowed_roles", match=models.MatchAny(any=list(tiers)))])


def authorized(payload: dict, tiers: list[str]) -> bool:
    return bool(set(payload.get("allowed_roles") or []) & set(tiers))


def search(question: str, tiers: list[str], *, top_k: int | None = None, min_relevance: float | None = None,
           window: float = RELATIVE_WINDOW) -> dict:
    s = get_settings()
    top_k = top_k or s.retrieval_top_k
    min_rel = s.min_relevance if min_relevance is None else min_relevance
    stats = {"tiers": list(tiers), "candidates": 0, "kept": 0, "max_score": 0.0, "threshold": min_rel,
             "rbac_violations_blocked": 0, "fusion": "RRF(dense, bm25)"}
    if not tiers:
        return {"chunks": [], "stats": stats}
    client = indexer.get_client()
    if not client.collection_exists(indexer.collection_name()):
        return {"chunks": [], "stats": {**stats, "error": "collection missing — run ingestion"}}

    flt = rbac_filter(tiers)
    dense = embeddings.embed_dense_query(question)
    si, sv = embeddings.embed_sparse_query(question)
    prefetch = [models.Prefetch(query=dense, using=indexer.DENSE, filter=flt, limit=s.prefetch_k)]
    if si:
        prefetch.append(models.Prefetch(query=models.SparseVector(indices=si, values=sv), using=indexer.SPARSE,
                                        filter=flt, limit=s.prefetch_k))
    res = client.query_points(
        indexer.collection_name(), prefetch=prefetch, query=models.FusionQuery(fusion=models.Fusion.RRF),
        query_filter=flt, limit=s.prefetch_k, with_payload=True, with_vectors=[indexer.DENSE],
    )
    cands = []
    for rank, p in enumerate(res.points, start=1):
        if not authorized(p.payload, tiers):  # should be impossible — filter is applied server-side
            stats["rbac_violations_blocked"] += 1
            log.error("RBAC post-filter blocked chunk %s for tiers %s", p.id, tiers)
            continue
        vec = p.vector[indexer.DENSE] if isinstance(p.vector, dict) else p.vector
        cands.append({
            "id": str(p.id), "rank": rank, "rrf_score": round(float(p.score), 4),
            "score": round(embeddings.cosine(dense, vec), 4),
            **{k: p.payload.get(k) for k in ("citation", "text", "source_file", "section_title", "page_number",
                                             "sheet_name", "row_range", "doc_title", "allowed_roles")},
        })
    stats["candidates"] = len(cands)
    stats["max_score"] = max((c["score"] for c in cands), default=0.0)
    floor = max(min_rel, stats["max_score"] - window)
    kept = [c for c in cands if c["score"] >= floor][:top_k]  # RRF order preserved
    stats["kept"] = len(kept)
    return {"chunks": kept, "stats": stats}


def retrieve_node(state: AgentState) -> dict:
    out = search(state["question"], state.get("tiers", []))
    return {"chunks": out["chunks"], "retrieval": out["stats"], "retrieval_done": True}
