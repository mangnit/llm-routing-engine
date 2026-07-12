"""Batch text embedding with an on-disk cache for offline training.

Both Phase 2 trainers (router and verifier) need MiniLM embeddings of the full
RouterBench corpus — ~36k prompts plus ~36k weak-model answers, a few minutes
of CPU encoding. Embeddings are cached as ``.npy`` under ``data/`` (gitignored),
keyed by the embedding-model name and a content hash of the texts, so re-runs
and the second trainer pay nothing.

Uses ``gateway.cache.Embedder``'s underlying sentence-transformers model for
batched encoding (the Embedder itself only exposes single-text encode, which
would be needlessly slow here). Vectors are L2-normalized float32, matching
what the gateway computes at serve time.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Sequence

import numpy as np


def _corpus_key(model_name: str, texts: Sequence[str]) -> str:
    h = hashlib.sha256()
    h.update(model_name.encode())
    h.update(str(len(texts)).encode())
    for t in texts:
        h.update(t.encode("utf-8", errors="replace"))
        h.update(b"\x00")
    return h.hexdigest()[:16]


def embed_corpus(
    texts: Sequence[str],
    *,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    cache_dir: Path = Path("data"),
    tag: str = "corpus",
    batch_size: int = 128,
    log_every: int = 2048,
) -> np.ndarray:
    """Return (n, dim) float32 L2-normalized embeddings, cached on disk by content."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = _corpus_key(model_name, texts)
    cache_path = cache_dir / f"emb_{tag}_{key}.npy"
    if cache_path.exists():
        vecs = np.load(cache_path)
        if vecs.shape[0] == len(texts):
            print(f"[embed] using cached {cache_path.name} {vecs.shape}")
            return vecs
        print(f"[embed] cache {cache_path.name} row-count mismatch — re-encoding")

    from gateway.cache import Embedder

    model = Embedder(model_name)._ensure_model()
    print(f"[embed] encoding {len(texts)} texts (tag={tag}, batch={batch_size})...", flush=True)
    chunks: list[np.ndarray] = []
    for start in range(0, len(texts), log_every):
        chunk = list(texts[start : start + log_every])
        chunks.append(
            model.encode(chunk, batch_size=batch_size, normalize_embeddings=True,
                         show_progress_bar=False).astype(np.float32)
        )
        print(f"[embed] {min(start + log_every, len(texts))}/{len(texts)}", flush=True)
    vecs = np.concatenate(chunks, axis=0)
    np.save(cache_path, vecs)
    print(f"[embed] cached {cache_path.name} {vecs.shape}")
    return vecs


def stratified_split(
    groups: np.ndarray, test_frac: float = 0.2, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Index split stratified by ``groups`` (e.g. eval_name): (train_idx, test_idx).

    Each group contributes ~test_frac of its rows to the held-out set, so no
    eval set is entirely absent from either side (RouterBench's ~60 eval sets
    vary wildly in difficulty; an unstratified split can skew the label rate).
    """
    rng = np.random.default_rng(seed)
    test_mask = np.zeros(len(groups), dtype=bool)
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        rng.shuffle(idx)
        n_test = max(1, int(round(len(idx) * test_frac))) if len(idx) > 1 else 0
        test_mask[idx[:n_test]] = True
    train_idx = np.flatnonzero(~test_mask)
    test_idx = np.flatnonzero(test_mask)
    print(f"[split] train={len(train_idx)} test={len(test_idx)} (stratified by {len(np.unique(groups))} groups, seed={seed})")
    return train_idx, test_idx
