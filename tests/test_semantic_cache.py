"""Semantic cache: near-duplicate hits, dissimilar misses, sim telemetry, persistence."""

from __future__ import annotations

import pytest

from gateway.cache import SemanticCache
from tests.conftest import requires_redis

PROMPT = "What is the capital of France?"
NEAR_DUPLICATE = "what is the capital of France???"
UNRELATED = "Write a haiku about distributed database replication."
PAYLOAD = {"text": "Paris.", "model": "gpt-4", "prompt_tokens": 7, "completion_tokens": 2, "cost_usd": 0.003}

pytestmark = [requires_redis, pytest.mark.anyio]


@pytest.fixture
def cache(redis_client, embedder):
    c = SemanticCache(redis_client, embedder, threshold=0.90, index_path=None)
    c.load()
    return c


async def test_empty_index_is_a_clean_miss(cache):
    probe = await cache.lookup(PROMPT)
    assert probe.payload is None and probe.sim is None


async def test_near_duplicate_hits_and_reports_sim(cache):
    await cache.add(PROMPT, PAYLOAD)
    probe = await cache.lookup(NEAR_DUPLICATE)
    assert probe.payload == PAYLOAD
    assert probe.sim is not None and probe.sim >= 0.90


async def test_dissimilar_misses_but_still_reports_sim(cache):
    await cache.add(PROMPT, PAYLOAD)
    probe = await cache.lookup(UNRELATED)
    assert probe.payload is None
    assert probe.sim is not None and probe.sim < 0.90  # logged for Phase 3 calibration


async def test_missing_redis_payload_degrades_to_miss(cache, redis_client):
    entry_id = await cache.add(PROMPT, PAYLOAD)
    await redis_client.delete(f"sem:{entry_id}")
    probe = await cache.lookup(PROMPT)
    assert probe.payload is None and probe.sim is not None and probe.sim > 0.99


async def test_static_mode_reports_threshold_and_nearest_entry(cache):
    entry_id = await cache.add(PROMPT, PAYLOAD)
    probe = await cache.lookup(UNRELATED)
    # A below-threshold miss still names its nearest neighbor (Phase 3 signal).
    assert probe.payload is None and probe.entry_id == entry_id
    assert probe.threshold == 0.90 and probe.threshold_source == "static"


async def test_per_entry_threshold_rejects_what_static_would_admit(cache):
    entry_id = await cache.add(PROMPT, PAYLOAD)
    cache.set_thresholds({entry_id: 0.999}, fallback=0.5)
    probe = await cache.lookup(NEAR_DUPLICATE)  # sim ≈ 0.95: static 0.90 would hit
    assert probe.payload is None
    assert probe.entry_id == entry_id
    assert probe.threshold == 0.999 and probe.threshold_source == "entry"


async def test_unknown_entry_uses_the_fallback(cache):
    entry_id = await cache.add(PROMPT, PAYLOAD)
    cache.set_thresholds({}, fallback=0.5)  # entry not in the calibrated map
    probe = await cache.lookup(NEAR_DUPLICATE)
    assert probe.payload == PAYLOAD  # 0.95 ≥ fallback 0.5
    assert probe.threshold == 0.5 and probe.threshold_source == "fallback"
    cache.set_thresholds({}, fallback=0.99)
    probe = await cache.lookup(NEAR_DUPLICATE)
    assert probe.payload is None  # same sim, conservative fallback rejects
    assert probe.entry_id == entry_id


async def test_clearing_thresholds_restores_static_behavior(cache):
    await cache.add(PROMPT, PAYLOAD)
    cache.set_thresholds({}, fallback=0.999)
    assert (await cache.lookup(NEAR_DUPLICATE)).payload is None
    cache.set_thresholds(None, None)
    probe = await cache.lookup(NEAR_DUPLICATE)
    assert probe.payload == PAYLOAD and probe.threshold_source == "static"


async def test_per_entry_requires_fallback(cache):
    with pytest.raises(ValueError):
        cache.set_thresholds({"someid": 0.9}, fallback=None)


async def test_verified_duplicate_serves_despite_disabled_fallback(cache):
    entry_id = await cache.add(PROMPT, PAYLOAD)
    cache.set_thresholds({}, fallback=2.0)  # thresholds admit nothing
    probe = await cache.lookup(PROMPT)  # sim = 1.0, stored prompt matches
    assert probe.payload == PAYLOAD
    assert probe.entry_id == entry_id and probe.threshold_source == "verified"


async def test_identity_claim_without_proof_is_demoted(cache, redis_client):
    import json as _json

    entry_id = await cache.add(PROMPT, PAYLOAD)
    # Legacy shape: bare payload, no stored prompt — identity can't be proven
    # (same degrade as an embedding-truncation twin with a different text).
    await redis_client.set(f"sem:{entry_id}", _json.dumps(PAYLOAD))
    cache.set_thresholds({}, fallback=0.5)
    probe = await cache.lookup(PROMPT)  # sim = 1.0 but unverifiable
    assert probe.payload is None
    assert probe.threshold_source == "dup-mismatch"
    # static mode is untouched Phase 1 behavior: same probe is served
    cache.set_thresholds(None, None)
    probe = await cache.lookup(PROMPT)
    assert probe.payload == PAYLOAD and probe.threshold_source == "static"


async def test_persistence_roundtrip(redis_client, embedder, tmp_path):
    path = tmp_path / "sem.faiss"
    first = SemanticCache(redis_client, embedder, threshold=0.90, index_path=path)
    first.load()
    await first.add(PROMPT, PAYLOAD)
    first.save()

    reloaded = SemanticCache(redis_client, embedder, threshold=0.90, index_path=path)
    reloaded.load()
    assert reloaded.size == 1
    probe = await reloaded.lookup(NEAR_DUPLICATE)
    assert probe.payload == PAYLOAD
