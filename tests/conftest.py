"""Shared fixtures. Tests that need Redis use db 15 (flushed around each test)
and skip cleanly when no local Redis is reachable — run scripts/check_env.py first.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root

TEST_REDIS_URL = "redis://localhost:6379/15"


def _redis_up() -> bool:
    import redis

    try:
        return bool(redis.Redis.from_url(TEST_REDIS_URL, socket_connect_timeout=1).ping())
    except redis.RedisError:
        return False


REDIS_UP = _redis_up()
requires_redis = pytest.mark.skipif(not REDIS_UP, reason="Redis not reachable — run scripts/check_env.py")


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(scope="session")
def embedder():
    """Session-scoped: the sentence-transformers model load is the expensive part."""
    from gateway.cache import Embedder

    e = Embedder()
    e.encode_sync("warmup")
    return e


@pytest.fixture
async def redis_client():
    import redis.asyncio as aioredis

    client = aioredis.from_url(TEST_REDIS_URL)
    await client.flushdb()
    yield client
    await client.flushdb()
    await client.aclose()
