"""Offline evaluation of the route-then-cascade policy (spec §2.1 + §2.2).

Policy for query q with router probability p = P_θ(strong ≻ weak | q) and
verifier score g = g(q, a_weak):

    p ≥ α          → serve strong          (cost: strong)
    p < α, g ≥ τ   → serve weak            (cost: weak)
    p < α, g < τ   → escalate to strong    (cost: weak + strong — the weak
                                            call already happened; honest
                                            accounting per §2.2's Σ pᵢ(q)·cᵢ)

Sweeping the (α, τ) grid over RouterBench outcomes traces the achievable
cost/quality surface; its Pareto front is the Phase 2 headline artifact.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .data import RoutingDataset


@dataclass(frozen=True)
class CascadePoint:
    """One (α, τ) operating point. Attribute names match RoutePoint so the
    Phase 0 ``pareto_front`` (duck-typed) works on mixed collections."""

    alpha: float
    tau: float
    cost_per_query: float
    mean_quality: float
    strong_fraction: float  # served by strong overall (routed + escalated)
    routed_strong_fraction: float  # sent to strong by the router alone
    escalation_rate: float  # of weak-tier queries, fraction rejected by g


def evaluate_cascade(
    ds: RoutingDataset,
    router_probs: np.ndarray,
    verifier_scores: np.ndarray,
    alpha: float,
    tau: float,
) -> CascadePoint:
    routed_strong = router_probs >= alpha
    weak_tier = ~routed_strong
    escalated = weak_tier & (verifier_scores < tau)
    served_strong = routed_strong | escalated

    quality = np.where(served_strong, ds.strong_quality, ds.weak_quality)
    cost = np.where(routed_strong, ds.strong_cost, ds.weak_cost)  # everyone pays their first call
    cost = cost + np.where(escalated, ds.strong_cost, 0.0)  # escalation pays the strong call too

    n_weak_tier = int(weak_tier.sum())
    return CascadePoint(
        alpha=alpha,
        tau=tau,
        cost_per_query=float(cost.mean()),
        mean_quality=float(quality.mean()),
        strong_fraction=float(served_strong.mean()),
        routed_strong_fraction=float(routed_strong.mean()),
        escalation_rate=float(escalated.sum() / n_weak_tier) if n_weak_tier else 0.0,
    )


def grid_sweep(
    ds: RoutingDataset,
    router_probs: np.ndarray,
    verifier_scores: np.ndarray,
    alphas: Sequence[float],
    taus: Sequence[float],
) -> list[CascadePoint]:
    return [
        evaluate_cascade(ds, router_probs, verifier_scores, float(a), float(t))
        for a in alphas
        for t in taus
    ]


def pick_operating_point(
    points: Sequence[CascadePoint], strong_quality: float, retention: float
) -> CascadePoint:
    """Cheapest grid point with quality ≥ retention × always-strong quality."""
    target = retention * strong_quality
    ok = [p for p in points if p.mean_quality >= target]
    if not ok:
        best = max(points, key=lambda p: p.mean_quality)
        print(f"[cascade] WARNING: no (α, τ) reaches {retention:.0%} of always-strong quality; "
              f"falling back to max-quality point (α={best.alpha:.4f}, τ={best.tau:.4f})")
        return best
    return min(ok, key=lambda p: p.cost_per_query)
