"""Local LLM client (Ollama HTTP API) and the offline mock provider.

Only `OLLAMA_BASE_URL` is ever contacted — by default a localhost / compose-network address.
"""
from __future__ import annotations

import json
import logging
import re
import time
from functools import lru_cache
from typing import Any

import httpx

from src.config import get_settings

log = logging.getLogger(__name__)


class LLMError(Exception):
    pass


def _strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def parse_json(text: str) -> dict:
    text = _strip_think(text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
    raise LLMError(f"model did not return valid JSON: {text[:200]!r}")


class OllamaLLM:
    is_mock = False

    def __init__(self) -> None:
        s = get_settings()
        self.base = s.ollama_base_url.rstrip("/")
        self.model = s.ollama_model
        self.think = s.ollama_think
        self.timeout = s.llm_timeout_s
        self.num_ctx = s.llm_num_ctx
        self.num_thread = s.cpu_threads
        self.temperature = s.llm_temperature
        self._http = httpx.Client(timeout=httpx.Timeout(self.timeout, connect=5.0))

    @property
    def name(self) -> str:
        return f"ollama:{self.model}"

    def chat(self, system: str, user: str, *, schema: dict | None = None, max_tokens: int = 512) -> tuple[str, dict]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            "options": {"temperature": self.temperature, "num_ctx": self.num_ctx, "num_predict": max_tokens,
                        "seed": 7},
            "keep_alive": "30m",
        }
        if self.num_thread:
            body["options"]["num_thread"] = self.num_thread
        if schema is not None:
            body["format"] = schema
        if self.think is not None:
            body["think"] = self.think
        t0 = time.perf_counter()
        try:
            r = self._http.post(f"{self.base}/api/chat", json=body)
            r.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMError(f"Ollama request failed: {exc}") from exc
        data = r.json()
        meta = {
            "model": self.model, "ms": round((time.perf_counter() - t0) * 1000, 1),
            "prompt_tokens": data.get("prompt_eval_count"), "completion_tokens": data.get("eval_count"),
        }
        return _strip_think(data.get("message", {}).get("content", "")), meta

    def chat_json(self, system: str, user: str, schema: dict, max_tokens: int = 384) -> tuple[dict, dict]:
        text, meta = self.chat(system, user, schema=schema, max_tokens=max_tokens)
        return parse_json(text), meta

    def health(self) -> dict:
        try:
            r = self._http.get(f"{self.base}/api/tags", timeout=3.0)
            r.raise_for_status()
            names = [m.get("name", "") for m in r.json().get("models", [])]
            present = any(n == self.model or n.split(":")[0] == self.model for n in names) or \
                self.model in names or f"{self.model}:latest" in names
            return {"ok": present, "provider": "ollama", "model": self.model,
                    "detail": "model available" if present else f"model not pulled (have: {names[:5]})"}
        except Exception as exc:
            return {"ok": False, "provider": "ollama", "model": self.model, "detail": f"unreachable: {exc}"}


class MockLLM:
    """Deterministic offline stand-in. Nodes detect `is_mock` and use their rule-based paths."""

    is_mock = True
    name = "mock:deterministic"
    model = "mock"

    def chat(self, *a, **k):  # pragma: no cover - never called by design
        raise LLMError("mock provider has no generative model")

    chat_json = chat

    def health(self) -> dict:
        return {"ok": True, "provider": "mock", "model": "deterministic-rules",
                "detail": "offline mock mode (rule-based router/planner/extractive synthesizer)"}


@lru_cache
def get_llm():
    return MockLLM() if get_settings().llm_provider == "mock" else OllamaLLM()
