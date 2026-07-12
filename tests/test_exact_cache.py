"""Exact cache: key semantics (pure) + Redis round-trip."""

from __future__ import annotations

import pytest

from gateway.cache.exact import ExactCache, exact_key
from tests.conftest import requires_redis

MSGS = [{"role": "user", "content": "What is the capital of France?"}]
PARAMS = {"temperature": None, "top_p": None, "max_tokens": None, "n": None, "stop": None}


def test_key_is_deterministic():
    assert exact_key("gpt-4", MSGS, PARAMS) == exact_key("gpt-4", MSGS, PARAMS)


def test_key_varies_with_model_messages_and_params():
    base = exact_key("gpt-4", MSGS, PARAMS)
    assert exact_key("mistral-7b", MSGS, PARAMS) != base
    assert exact_key("gpt-4", [{"role": "user", "content": "hi"}], PARAMS) != base
    assert exact_key("gpt-4", MSGS, PARAMS | {"temperature": 0.7}) != base
    # Whitespace variants are different exact keys — that's the semantic layer's job.
    assert exact_key("gpt-4", [{"role": "user", "content": "What is the capital of France? "}], PARAMS) != base


@requires_redis
@pytest.mark.anyio
async def test_put_get_roundtrip(redis_client):
    cache = ExactCache(redis_client)
    key = exact_key("gpt-4", MSGS, PARAMS)
    assert await cache.get(key) is None

    payload = {"text": "Paris.", "model": "gpt-4", "prompt_tokens": 7, "completion_tokens": 2, "cost_usd": 0.003}
    await cache.put(key, payload)
    assert await cache.get(key) == payload
