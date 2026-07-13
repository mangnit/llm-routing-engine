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
    # Phase 4: master cache switch for the ablation matrix. Off ⇒ both cache
    # ramps ([1] exact, [2] semantic) are skipped entirely — no lookups and no
    # writes — so a drive measures router/cascade behavior in isolation.
    cache_enabled: bool = True
    # Phase 2: predictive router + cascade verifier (spec §2.1 / §2.2).
    # Router disabled (flag off or artifacts missing) ⇒ exact Phase 1 behavior —
    # this is the router-on/off ablation switch.
    router_enabled: bool = True
    cascade_enabled: bool = True
    artifacts_dir: str = "artifacts"
    # None ⇒ use the thresholds calibrated into the artifact config.json files.
    router_alpha: float | None = None
    verifier_tau: float | None = None
    # "" ⇒ use the pair names recorded in the router artifact config.
    weak_model: str = ""
    strong_model: str = ""
    # Phase 3: vCache-style adaptive semantic cache (spec §2.3 upgrade).
    # Disabled (flag off or artifact missing) ⇒ exact Phase 1 static-θ behavior —
    # this is the static-vs-adaptive ablation switch.
    vcache_enabled: bool = True
    # Error bound δ: max acceptable P(incorrect hit). Calibration-time parameter;
    # the gateway records it and warns if the loaded artifact was built at a
    # different δ.
    vcache_delta: float = 0.05
    vcache_thresholds_path: str = "artifacts/cache_thresholds.json"
    # Shadow labeling for offline calibration (meaningful with the replay
    # backend): on every request, log whether serving the nearest cached
    # neighbor would have matched a fresh model call. Never on in production.
    semcache_shadow: bool = False

    @classmethod
    def from_env(cls) -> GatewayConfig:
        """Build a config, overriding any field from ``GATEWAY_<FIELD_UPPER>``."""
        overrides: dict[str, object] = {}
        for f in fields(cls):
            raw = os.environ.get(_ENV_PREFIX + f.name.upper())
            if raw is None:
                continue
            if f.type == "float" or f.type == "float | None":
                overrides[f.name] = float(raw)
            elif f.type == "bool":
                overrides[f.name] = raw.strip().lower() in {"1", "true", "yes", "on"}
            else:
                overrides[f.name] = raw
        return cls(**overrides)  # type: ignore[arg-type]

    @property
    def telemetry_file(self) -> Path | None:
        return Path(self.telemetry_path) if self.telemetry_path else None

    @property
    def index_file(self) -> Path | None:
        return Path(self.semantic_index_path) if self.semantic_index_path else None
