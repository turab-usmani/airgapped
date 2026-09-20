"""Central configuration, loaded from environment / `.env` (Pydantic v2 settings)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent

# Access tiers that a document can be tagged with.
TIERS: tuple[str, ...] = ("public", "engineering", "hr", "finance")
# User roles selectable in the UI.
ROLES: tuple[str, ...] = ("public", "engineering", "hr", "finance", "admin")

# Role -> tiers it may read. This is the single source of truth for RBAC.
ROLE_ACCESS: dict[str, tuple[str, ...]] = {
    "public": ("public",),
    "engineering": ("public", "engineering"),
    "hr": ("public", "hr"),
    "finance": ("public", "finance"),
    "admin": TIERS,
}

REFUSAL_TEXT = "I cannot answer this based on the internal documents available to your role."


def accessible_tiers(role: str) -> tuple[str, ...]:
    """Tiers readable by `role`. Unknown roles get nothing (fail closed)."""
    return ROLE_ACCESS.get((role or "").strip().lower(), ())


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", env_file_encoding="utf-8", extra="ignore")

    # LLM
    llm_provider: Literal["ollama", "mock"] = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:3b"
    ollama_think: bool | None = None
    llm_timeout_s: float = 180.0
    llm_num_ctx: int = 4096
    # Cap CPU threads used by Ollama inference and ONNX embeddings (None = use all cores)
    cpu_threads: int | None = None
    llm_temperature: float = 0.0

    # Qdrant
    qdrant_url: str | None = None
    qdrant_path: str = "storage/qdrant"
    qdrant_collection: str = "meridian_intranet"

    # Embeddings
    dense_model: str = "BAAI/bge-small-en-v1.5"
    sparse_model: str = "Qdrant/bm25"
    fastembed_cache: str = "storage/fastembed_cache"

    # Retrieval
    retrieval_top_k: int = 5
    prefetch_k: int = 24
    min_relevance: float = 0.62  # min dense cosine for a chunk to reach the LLM

    # Chunking (approximate tokens)
    chunk_tokens: int = 500
    chunk_overlap_tokens: int = 80

    # Data
    data_dir: str = "data/intranet"
    sqlite_path: str = "data/intranet/operations.db"
    sheets_db_path: str = "storage/sheets.db"
    catalog_path: str = "storage/catalog.json"
    use_docling: bool = False
    max_upload_mb: int = 25

    # Sandbox
    sql_row_limit: int = 200
    sql_timeout_s: float = 5.0

    @field_validator("ollama_think", "qdrant_url", "cpu_threads", mode="before")
    @classmethod
    def _blank_is_none(cls, v):
        return None if isinstance(v, str) and not v.strip() else v

    def path(self, value: str) -> Path:
        p = Path(value)
        return p if p.is_absolute() else ROOT / p

    @property
    def data_path(self) -> Path:
        return self.path(self.data_dir)

    @property
    def manifest_path(self) -> Path:
        return self.data_path / "manifest.json"

    @property
    def upload_path(self) -> Path:
        return self.data_path / "uploads"


@lru_cache
def get_settings() -> Settings:
    return Settings()
