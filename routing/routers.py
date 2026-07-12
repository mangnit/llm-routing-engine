"""Routing policies.

Every router maps a dataset to one score per query in [0, 1], where higher means
more evidence the strong model is needed. The decision rule itself (spec §2.1,
``route to strong ⟺ score ≥ threshold``) is applied in ``metrics.sweep`` — so
Phase 2's learned router, whose score is P_θ(strong ≻ weak | q) swept over α,
drops in without touching metrics or plotting.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from .data import RoutingDataset


class Router(Protocol):
    """A routing policy: per-query scores in [0, 1]; higher = route to strong."""

    name: str

    def scores(self, ds: RoutingDataset) -> np.ndarray: ...


class AlwaysWeak:
    """Baseline: every query to the weak model (score 0 never clears a threshold > 0)."""

    name = "always-weak"

    def scores(self, ds: RoutingDataset) -> np.ndarray:
        return np.zeros(ds.n)


class AlwaysStrong:
    """Baseline: every query to the strong model (score 1 clears any threshold ≤ 1)."""

    name = "always-strong"

    def scores(self, ds: RoutingDataset) -> np.ndarray:
        return np.ones(ds.n)


class RandomRouter:
    """Baseline: uniform random scores; threshold t routes a (1 − t) fraction to strong.

    Sweeping t ∈ [0, 1] traces the random-mix interpolation line between the
    always-weak and always-strong points. Scores are computed once per instance
    (seeded) so a sweep evaluates one fixed random assignment at every threshold.
    """

    name = "random"

    def __init__(self, seed: int = 42) -> None:
        self._seed = seed
        self._cache: np.ndarray | None = None

    def scores(self, ds: RoutingDataset) -> np.ndarray:
        if self._cache is None or len(self._cache) != ds.n:
            self._cache = np.random.default_rng(self._seed).random(ds.n)
        return self._cache


class PromptLengthRouter:
    """Trivial threshold router: rank-normalized prompt length as a difficulty proxy.

    Ranks (rather than raw lengths) make thresholds interpretable as quantiles:
    threshold t sends exactly the longest (1 − t) fraction of traffic to strong,
    giving an evenly spaced sweep regardless of the length distribution.
    """

    name = "prompt-length"

    def scores(self, ds: RoutingDataset) -> np.ndarray:
        lengths = np.array([len(p) for p in ds.prompts], dtype=float)
        ranks = np.argsort(np.argsort(lengths, kind="stable"), kind="stable")
        return ranks / max(ds.n - 1, 1)
