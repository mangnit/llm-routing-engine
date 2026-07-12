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
