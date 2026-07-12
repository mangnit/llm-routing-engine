"""Gateway configuration.

A frozen dataclass with environment-variable overrides (``GATEWAY_*``) so the
service is configurable without code changes. No pydantic-settings dependency —
the surface is small enough for a hand-rolled ``from_env``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path

_ENV_PREFIX = "GATEWAY_"


@dataclass(frozen=True)
class GatewayConfig:
    """Runtime settings for the gateway, caches, backend, and telemetry."""

    redis_url: str = "redis://localhost:6379/0"
    backend: str = "replay"  # "replay" (RouterBench) or "echo" (tests/dev)
    # Semantic cache: static cosine-similarity threshold θ (spec §2.3 baseline).
    semantic_threshold: float = 0.90
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    # Persisted FAISS index location; "" disables persistence (tests).
    semantic_index_path: str = "data/semantic_cache.faiss"
    telemetry_path: str = "results/telemetry.jsonl"
    data_dir: str = "data"
    # Replay backend: fallback model when the requested model matches nothing.
    default_model_hint: str = "gpt-4"
    exact_namespace: str = "exact"
    semantic_namespace: str = "sem"

    @classmethod
    def from_env(cls) -> GatewayConfig:
        """Build a config, overriding any field from ``GATEWAY_<FIELD_UPPER>``."""
        overrides: dict[str, object] = {}
        for f in fields(cls):
            raw = os.environ.get(_ENV_PREFIX + f.name.upper())
            if raw is None:
                continue
            overrides[f.name] = float(raw) if f.type == "float" else raw
        return cls(**overrides)  # type: ignore[arg-type]

    @property
    def telemetry_file(self) -> Path | None:
        return Path(self.telemetry_path) if self.telemetry_path else None

    @property
    def index_file(self) -> Path | None:
        return Path(self.semantic_index_path) if self.semantic_index_path else None
