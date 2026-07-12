"""Exact-match cache: Redis string keys, O(1) GET.

The key is a SHA-256 over the canonical JSON of everything that determines the
output — requested model, full message list, and sampling parameters — so two
requests collide only when a replayed answer is genuinely interchangeable.
Payloads are small JSON blobs (completion text + serving metadata).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import redis.asyncio as aioredis


def exact_key(model: str, messages: list[dict[str, str]], params: dict[str, Any]) -> str:
    canonical = json.dumps(
        {"model": model, "messages": messages, "params": params},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ExactCache:
    """Redis-backed exact-match response cache."""

    def __init__(self, client: aioredis.Redis, namespace: str = "exact", ttl_s: int | None = None) -> None:
        self._client = client
        self._ns = namespace
        self._ttl = ttl_s

    def _k(self, key: str) -> str:
        return f"{self._ns}:{key}"

    async def get(self, key: str) -> dict[str, Any] | None:
        raw = await self._client.get(self._k(key))
        return json.loads(raw) if raw is not None else None

    async def put(self, key: str, payload: dict[str, Any]) -> None:
        await self._client.set(self._k(key), json.dumps(payload, ensure_ascii=False), ex=self._ttl)
