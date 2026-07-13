"""Semantic cache: sentence-transformers embeddings + FAISS ANN + Redis payloads.

Design (spec §2.3):
- Embeddings are L2-normalized; the index is ``IndexFlatIP``, so inner product
  is exactly cosine similarity (and exact, not approximate — fine at this
  project's scale of ≤36k entries).
- A lookup returns the best similarity even on a miss: every request's
  (sim, θ) pair is telemetry, and Phase 3's vCache-style per-embedding
  thresholds are calibrated from exactly this data.
- Admission (Phase 3, vCache upgrade): when a calibrated ``{entry_id: t}`` map
  is loaded, a hit requires sim ≥ the *matched entry's own* threshold; entries
  absent from the map (including anything cached after calibration) use the
  conservative fallback. Without a map, the static global θ applies — exact
  Phase 1 behavior. All threshold math happens offline; the per-request cost
  here is one dict lookup.
- Verified-duplicate off-ramp (calibrated mode only): quantized sim = 1.0
  claims textual identity, and cosine cannot back that claim — MiniLM's
  256-token window makes *different* long prompts with a shared prefix embed
  identically (RouterBench's grade-school-math template collapses ~6k distinct
  problems onto one embedding). So the claim is checked: entries store their
  source prompt, and a sim-1.0 probe is served only if the stored prompt
  equals the incoming text (a true re-ask — zero-risk by construction);
  otherwise it is forced to miss. Calibrated thresholds govern only the
  sim < 1.0 band, and calibration excludes the identity bucket accordingly.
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
    """Outcome of a semantic probe.

    ``payload`` is None on a miss. ``sim``/``entry_id`` describe the top-1
    neighbor and are None only on an empty index — a below-threshold miss still
    reports its nearest neighbor (that's the Phase 3 calibration signal).
    ``threshold`` is the admission bound that was applied to this probe and
    ``threshold_source`` says where it came from ("static" | "entry" | "fallback").
    """

    payload: dict[str, Any] | None
    sim: float | None
    entry_id: str | None
    threshold: float | None = None
    threshold_source: str | None = None


def load_thresholds(path: Path) -> tuple[dict[str, float], float, dict]:
    """Parse a calibrated thresholds artifact: (per-entry map, fallback, meta)."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    entries = {str(k): float(v) for k, v in doc["entries"].items()}
    meta = {k: doc.get(k) for k in ("kind", "delta", "conf", "stats")}
    return entries, float(doc["fallback"]), meta


class SemanticCache:
    def __init__(
        self,
        client: aioredis.Redis,
        embedder: Embedder,
        threshold: float = 0.90,
        index_path: Path | None = None,
        namespace: str = "sem",
        per_entry: dict[str, float] | None = None,
        fallback: float | None = None,
    ) -> None:
        self._client = client
        self._embedder = embedder
        self.threshold = threshold
        self._index_path = index_path
        self._ns = namespace
        self._index: faiss.IndexFlatIP | None = None
        self._ids: list[str] = []
        self._write_lock = asyncio.Lock()
        self.set_thresholds(per_entry, fallback)

    def set_thresholds(self, per_entry: dict[str, float] | None, fallback: float | None) -> None:
        """Install (or clear, with None) calibrated per-entry admission bounds."""
        if per_entry is not None and fallback is None:
            raise ValueError("per-entry thresholds require a fallback for unseen entries")
        self._per_entry = per_entry
        self._fallback = fallback

    def bound_for(self, entry_id: str) -> tuple[float, str]:
        """Admission bound for a matched entry: (threshold, source)."""
        if self._per_entry is None:
            return self.threshold, "static"
        t = self._per_entry.get(entry_id)
        if t is None:
            return float(self._fallback), "fallback"  # type: ignore[arg-type]
        return t, "entry"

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
        """Top-1 cosine probe; a hit requires sim ≥ the entry's admission bound
        AND a live Redis payload. The nearest neighbor is always reported."""
        index = self._require_index()
        if index.ntotal == 0:
            return SemanticLookup(payload=None, sim=None, entry_id=None)

        vec = await self._embedder.encode(text)
        sims, rows = index.search(vec.reshape(1, -1), 1)
        # Quantize away float32 cosine noise (~1e-7): identical texts must not
        # straddle a calibrated boundary at the top of the sim range. The same
        # rounding is applied when calibrating (routing/vcache.py), so regions
        # and admissions live on one scale.
        sim = round(float(sims[0, 0]), 6)
        entry_id = self._ids[int(rows[0, 0])]

        # Calibrated mode, identity claim: sim = 1.0 must be a true re-ask.
        if self._per_entry is not None and sim >= 1.0:
            payload, prompt = await self._read(entry_id)
            if payload is not None and prompt == text:
                return SemanticLookup(payload=payload, sim=sim, entry_id=entry_id,
                                      threshold=1.0, threshold_source="verified")
            # Different text embedding as identical (truncation twin) or a
            # legacy/dangling entry that can't prove identity — force a miss.
            return SemanticLookup(payload=None, sim=sim, entry_id=entry_id,
                                  threshold=1.0, threshold_source="dup-mismatch")

        bound, src = self.bound_for(entry_id)
        if sim < bound:
            return SemanticLookup(payload=None, sim=sim, entry_id=entry_id,
                                  threshold=bound, threshold_source=src)

        payload = await self.get_payload(entry_id)
        # Index/Redis drift — degrade to a miss when the payload is gone.
        return SemanticLookup(payload=payload, sim=sim, entry_id=entry_id,
                              threshold=bound, threshold_source=src)

    async def _read(self, entry_id: str) -> tuple[dict[str, Any] | None, str | None]:
        """(payload, source prompt) — prompt is None for pre-Phase-3 entries."""
        raw = await self._client.get(f"{self._ns}:{entry_id}")
        if raw is None:
            return None, None
        doc = json.loads(raw)
        if "payload" in doc and "prompt" in doc:
            return doc["payload"], doc["prompt"]
        return doc, None  # legacy shape: bare payload, source prompt unknown

    async def get_payload(self, entry_id: str) -> dict[str, Any] | None:
        payload, _ = await self._read(entry_id)
        return payload

    async def add(self, text: str, payload: dict[str, Any]) -> str:
        """Store payload in Redis and the embedding in FAISS (atomically wrt other adds).

        The source prompt is stored alongside the payload so a later sim-1.0
        match can be verified as a true re-ask (see lookup); pre-Phase-3
        entries without it simply never take the verified-duplicate ramp.
        """
        index = self._require_index()
        vec = await self._embedder.encode(text)
        entry_id = uuid.uuid4().hex
        doc = {"prompt": text, "payload": payload}
        await self._client.set(f"{self._ns}:{entry_id}", json.dumps(doc, ensure_ascii=False))
        async with self._write_lock:
            index.add(vec.reshape(1, -1))
            self._ids.append(entry_id)
        return entry_id
