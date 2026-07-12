"""Semantic cache: sentence-transformers embeddings + FAISS ANN + Redis payloads.

Design (spec §2.3, static-threshold baseline):
- Embeddings are L2-normalized; the index is ``IndexFlatIP``, so inner product
  is exactly cosine similarity (and exact, not approximate — fine at this
  project's scale of ≤36k entries).
- A lookup returns the best similarity even on a miss: every request's
  (sim, θ) pair is telemetry, and Phase 3's vCache-style per-embedding
  thresholds are calibrated from exactly this data.
- Response payloads live in Redis (``sem:{id}``); FAISS holds only vectors
  plus an aligned id list, persisted to ``<index_path>`` and a ``.ids.json``
  sidecar. If Redis was flushed but the index survived (or vice versa), a
  dangling hit degrades to a miss rather than erroring.
- The cache is model-agnostic on purpose (standard GPTCache-style semantics):
  a hit may return an answer generated for a different requested model; the
  payload records which model produced it and telemetry surfaces that.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import redis.asyncio as aioredis

from .embedding import Embedder


@dataclass(frozen=True)
class SemanticLookup:
    """Outcome of a semantic probe: payload is None on a miss; sim is None only on an empty index."""

    payload: dict[str, Any] | None
    sim: float | None
    entry_id: str | None


class SemanticCache:
    def __init__(
        self,
        client: aioredis.Redis,
        embedder: Embedder,
        threshold: float = 0.90,
        index_path: Path | None = None,
        namespace: str = "sem",
    ) -> None:
        self._client = client
        self._embedder = embedder
        self.threshold = threshold
        self._index_path = index_path
        self._ns = namespace
        self._index: faiss.IndexFlatIP | None = None
        self._ids: list[str] = []
        self._write_lock = asyncio.Lock()

    # -- persistence -----------------------------------------------------

    def _ids_path(self) -> Path:
        assert self._index_path is not None
        return self._index_path.with_suffix(self._index_path.suffix + ".ids.json")

    def load(self) -> None:
        """Load a persisted index if present and consistent; otherwise start empty."""
        if self._index_path and self._index_path.exists() and self._ids_path().exists():
            index = faiss.read_index(str(self._index_path))
            ids = json.loads(self._ids_path().read_text())
            if index.ntotal == len(ids) and index.d == self._embedder.dim:
                self._index, self._ids = index, ids
                print(f"[semcache] loaded {index.ntotal} entries from {self._index_path}")
                return
            print("[semcache] persisted index inconsistent with ids/dim — starting empty")
        self._index = faiss.IndexFlatIP(self._embedder.dim)
        self._ids = []

    def save(self) -> None:
        if self._index_path is None or self._index is None:
            return
        self._index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(self._index_path))
        self._ids_path().write_text(json.dumps(self._ids))
        print(f"[semcache] saved {self._index.ntotal} entries to {self._index_path}")

    # -- cache operations ------------------------------------------------

    @property
    def size(self) -> int:
        return self._index.ntotal if self._index is not None else 0

    def _require_index(self) -> faiss.IndexFlatIP:
        if self._index is None:
            self.load()
        assert self._index is not None
        return self._index

    async def lookup(self, text: str) -> SemanticLookup:
        """Top-1 cosine probe; a hit requires sim ≥ θ AND a live Redis payload."""
        index = self._require_index()
        if index.ntotal == 0:
            return SemanticLookup(payload=None, sim=None, entry_id=None)

        vec = await self._embedder.encode(text)
        sims, rows = index.search(vec.reshape(1, -1), 1)
        sim = float(sims[0, 0])
        entry_id = self._ids[int(rows[0, 0])]
        if sim < self.threshold:
            return SemanticLookup(payload=None, sim=sim, entry_id=None)

        raw = await self._client.get(f"{self._ns}:{entry_id}")
        if raw is None:  # index/Redis drift — degrade to a miss
            return SemanticLookup(payload=None, sim=sim, entry_id=None)
        return SemanticLookup(payload=json.loads(raw), sim=sim, entry_id=entry_id)

    async def add(self, text: str, payload: dict[str, Any]) -> str:
        """Store payload in Redis and the embedding in FAISS (atomically wrt other adds)."""
        index = self._require_index()
        vec = await self._embedder.encode(text)
        entry_id = uuid.uuid4().hex
        await self._client.set(f"{self._ns}:{entry_id}", json.dumps(payload, ensure_ascii=False))
        async with self._write_lock:
            index.add(vec.reshape(1, -1))
            self._ids.append(entry_id)
        return entry_id
