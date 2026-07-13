"""Phase 3 e2e: shadow-mode labeling and calibrated per-entry admission.

Uses a deterministic prompt-keyed backend (not EchoBackend, whose reply embeds
the requested model name — the shadow ground-truth call would then never match
the cached text even for an identical prompt).
"""

from __future__ import annotations

import json
from typing import Sequence

import pytest
from fastapi.testclient import TestClient

from gateway.backends import BackendResult
from gateway.config import GatewayConfig
from gateway.schemas import ChatMessage, prompt_text
from tests.conftest import TEST_REDIS_URL, requires_redis

pytestmark = requires_redis

PROMPT = "What is the capital of France?"
NEAR_DUPLICATE = "what is the capital of France???"


class CanonBackend:
    """Answers depend only on the prompt — a stable ground truth for shadow labels."""

    name = "canon"

    async def generate(self, model: str, messages: Sequence[ChatMessage]) -> BackendResult:
        prompt = prompt_text(messages)
        return BackendResult(
            text=f"canonical answer for: {prompt}",
            model=f"canon-{model}",
            prompt_tokens=1,
            completion_tokens=1,
            cost_usd=0.001,
        )


def request_body(content: str, **extra) -> dict:
    return {"model": "gpt-4", "messages": [{"role": "user", "content": content}], **extra}


def make_client(tmp_path, **cfg_overrides) -> TestClient:
    import redis

    redis.Redis.from_url(TEST_REDIS_URL).flushdb()
    cfg = GatewayConfig(
        redis_url=TEST_REDIS_URL,
        semantic_index_path="",
        telemetry_path=str(tmp_path / "telemetry.jsonl"),
        router_enabled=False,
        **cfg_overrides,
    )
    from gateway.app import create_app

    return TestClient(create_app(cfg, backend=CanonBackend()))


def telemetry_rows(tmp_path) -> list[dict]:
    return [json.loads(l) for l in (tmp_path / "telemetry.jsonl").read_text().splitlines()]


def test_shadow_mode_labels_hits_and_misses(tmp_path):
    with make_client(tmp_path, vcache_enabled=False, semcache_shadow=True) as client:
        # 1) cold start: empty index — nothing to label
        client.post("/v1/chat/completions", json=request_body(PROMPT))
        # 2) near-duplicate: semantic hit; cached answer ≠ a fresh call for THIS prompt
        r2 = client.post("/v1/chat/completions", json=request_body(NEAR_DUPLICATE))
        # 3) same prompt, different sampling params: bypasses the exact cache,
        #    sim=1.0 semantic hit; cached answer == a fresh call
        r3 = client.post("/v1/chat/completions", json=request_body(PROMPT, temperature=0.5))

    assert r2.headers["x-gateway-route"] == "semantic_cache"
    assert r3.headers["x-gateway-route"] == "semantic_cache"
    rows = telemetry_rows(tmp_path)
    assert rows[0]["sem_entry_id"] is None and rows[0]["sem_shadow_correct"] is None
    assert rows[1]["sem_entry_id"] and rows[1]["sem_shadow_correct"] is False
    assert rows[2]["sem_entry_id"] == rows[1]["sem_entry_id"]
    assert rows[2]["sem_shadow_correct"] is True
    assert rows[1]["sim_threshold"] == 0.90 and rows[1]["sem_threshold_source"] == "static"


def test_calibrated_fallback_rejects_what_static_admits(tmp_path):
    artifact = tmp_path / "cache_thresholds.json"
    artifact.write_text(json.dumps({
        "kind": "vcache-thresholds", "delta": 0.05, "conf": 0.95,
        "fallback": 0.999, "stats": {}, "source": {}, "entries": {},
    }))
    with make_client(
        tmp_path, vcache_enabled=True, vcache_thresholds_path=str(artifact)
    ) as client:
        client.post("/v1/chat/completions", json=request_body(PROMPT))
        r2 = client.post("/v1/chat/completions", json=request_body(NEAR_DUPLICATE))
        r3 = client.post("/v1/chat/completions", json=request_body(PROMPT, temperature=0.5))

    # Near-duplicate: static θ=0.90 would admit, the conservative fallback rejects.
    assert r2.headers["x-gateway-route"].startswith("model:")
    assert 0.90 <= float(r2.headers["x-gateway-sim"]) < 0.999
    assert r2.headers["x-gateway-sim-threshold"] == "0.9990"
    # Identical prompt (sim ≈ 1.0) still clears the fallback.
    assert r3.headers["x-gateway-route"] == "semantic_cache"

    rows = telemetry_rows(tmp_path)
    assert rows[1]["sem_threshold_source"] == "fallback"
    assert rows[1]["sim_threshold"] == pytest.approx(0.999)
    assert rows[1]["sem_shadow_correct"] is None  # shadow off: no labeling work


def test_missing_artifact_degrades_to_static(tmp_path):
    with make_client(
        tmp_path, vcache_enabled=True,
        vcache_thresholds_path=str(tmp_path / "does_not_exist.json"),
    ) as client:
        client.post("/v1/chat/completions", json=request_body(PROMPT))
        r2 = client.post("/v1/chat/completions", json=request_body(NEAR_DUPLICATE))

    assert r2.headers["x-gateway-route"] == "semantic_cache"  # exact Phase 1 behavior
    rows = telemetry_rows(tmp_path)
    assert rows[1]["sem_threshold_source"] == "static" and rows[1]["sim_threshold"] == 0.90
