"""FastEmbed (ONNX, CPU) dense + BM25 sparse encoders, loaded once per process."""
from __future__ import annotations

import os
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np

from src.config import get_settings

# bge-*-v1.5 recommends this instruction for short query -> passage retrieval.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

_lock = threading.Lock()


def _hf_repo(cls, model_name: str) -> str:
    for m in cls.list_supported_models():
        if m["model"].lower() == model_name.lower():
            return (m.get("sources") or {}).get("hf") or model_name
    return model_name


def _is_cached(cache: Path, repo: str) -> bool:
    snaps = cache / f"models--{repo.replace('/', '--')}" / "snapshots"
    return snaps.is_dir() and any(p.is_dir() and any(p.iterdir()) for p in snaps.iterdir())


def _offline_if_cached() -> None:
    """Once EVERY configured model is cached, forbid Hugging Face Hub network access (air-gap mode).

    The flag is process-wide, so it must not be set while any model still needs its first download.
    """
    from fastembed import SparseTextEmbedding, TextEmbedding

    s = get_settings()
    cache = s.path(s.fastembed_cache)
    repos = [_hf_repo(TextEmbedding, s.dense_model), _hf_repo(SparseTextEmbedding, s.sparse_model)]
    if all(_is_cached(cache, r) for r in repos):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")


@lru_cache
def _dense():
    from fastembed import TextEmbedding

    _offline_if_cached()
    s = get_settings()
    return TextEmbedding(model_name=s.dense_model, cache_dir=str(s.path(s.fastembed_cache)), threads=s.cpu_threads)


@lru_cache
def _sparse():
    from fastembed import SparseTextEmbedding

    _offline_if_cached()
    s = get_settings()
    return SparseTextEmbedding(model_name=s.sparse_model, cache_dir=str(s.path(s.fastembed_cache)),
                               threads=s.cpu_threads)


def dense_dim() -> int:
    return len(embed_dense_query("dimension probe"))


def embed_dense_docs(texts: list[str]) -> list[list[float]]:
    with _lock:
        return [v.tolist() for v in _dense().embed(texts, batch_size=32)]


def embed_dense_query(text: str) -> list[float]:
    prefix = BGE_QUERY_PREFIX if "bge" in get_settings().dense_model.lower() else ""
    with _lock:
        return next(iter(_dense().embed([prefix + text]))).tolist()


def embed_sparse_docs(texts: list[str]) -> list[tuple[list[int], list[float]]]:
    with _lock:
        return [(e.indices.tolist(), e.values.tolist()) for e in _sparse().embed(texts, batch_size=32)]


def embed_sparse_query(text: str) -> tuple[list[int], list[float]]:
    with _lock:
        e = next(iter(_sparse().query_embed(text)))
    return e.indices.tolist(), e.values.tolist()


def cosine(a, b) -> float:
    a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b)) or 1.0
    return float(a @ b / denom)


def warmup() -> None:
    embed_dense_query("warmup")
    embed_sparse_query("warmup")
