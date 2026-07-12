"""Evaluation of routing policies: cost/quality points, oracles, Pareto front."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .data import RoutingDataset
from .routers import Router


@dataclass(frozen=True)
class RoutePoint:
    """One routing configuration evaluated offline = one point on the frontier plot."""

    router: str
    threshold: float | None  # None for oracles and fixed baselines
    cost_per_query: float
    mean_quality: float
    strong_fraction: float


def evaluate_mask(strong_mask: np.ndarray, ds: RoutingDataset) -> tuple[float, float]:
    """Mean (cost, quality) when `strong_mask` queries go strong and the rest go weak."""
    cost = float(np.where(strong_mask, ds.strong_cost, ds.weak_cost).mean())
    quality = float(np.where(strong_mask, ds.strong_quality, ds.weak_quality).mean())
    return cost, quality


def evaluate_at(
    router: Router,
    ds: RoutingDataset,
    threshold: float,
    *,
    label_threshold: bool = True,
) -> RoutePoint:
    """Apply the decision rule (score ≥ threshold → strong) and score the outcome."""
    mask = router.scores(ds) >= threshold
    cost, quality = evaluate_mask(mask, ds)
    return RoutePoint(
        router=router.name,
        threshold=threshold if label_threshold else None,
        cost_per_query=cost,
        mean_quality=quality,
        strong_fraction=float(mask.mean()),
    )


def sweep(router: Router, ds: RoutingDataset, thresholds: np.ndarray) -> list[RoutePoint]:
    return [evaluate_at(router, ds, float(t)) for t in thresholds]


def oracle_pair(ds: RoutingDataset) -> RoutePoint:
    """Perfect weak/strong routing: strong iff strictly better, ties to the cheaper side."""
    better = ds.strong_quality > ds.weak_quality
    tie = ds.strong_quality == ds.weak_quality
    cheaper = ds.strong_cost < ds.weak_cost
    mask = better | (tie & cheaper)
    cost, quality = evaluate_mask(mask, ds)
    return RoutePoint("oracle (pair)", None, cost, quality, float(mask.mean()))


def oracle_all(ds: RoutingDataset) -> RoutePoint:
    """Global upper bound: per query, best quality over ALL models, cheapest among ties.

    NaN outcomes are masked out (a model with no recorded outcome can't be chosen).
    """
    quality = np.where(np.isnan(ds.quality), -np.inf, ds.quality)
    cost = np.where(np.isnan(ds.cost), np.inf, ds.cost)
    best_q = quality.max(axis=1)
    in_argmax = quality >= best_q[:, None]
    cost_among_best = np.where(in_argmax, cost, np.inf)
    best_c = cost_among_best.min(axis=1)
    valid = np.isfinite(best_q) & np.isfinite(best_c)
    if not valid.all():
        print(f"[oracle] excluded {int((~valid).sum())} rows with no usable outcome")
    chose_strong = np.argmin(cost_among_best, axis=1) == ds.strong_idx
    return RoutePoint(
        "oracle (all models)",
        None,
        float(best_c[valid].mean()),
        float(best_q[valid].mean()),
        float(chose_strong[valid].mean()),
    )


def pareto_front(points: Sequence[RoutePoint]) -> list[RoutePoint]:
    """Non-dominated subset: no other point is at most as costly AND strictly better.

    Sort by cost ascending (quality descending as tie-break), keep points that
    raise the running quality maximum. O(n log n).
    """
    ordered = sorted(points, key=lambda p: (p.cost_per_query, -p.mean_quality))
    front: list[RoutePoint] = []
    best_quality = -np.inf
    for p in ordered:
        if p.mean_quality > best_quality:
            front.append(p)
            best_quality = p.mean_quality
    return front


def summary_table(points: Sequence[RoutePoint], front: Sequence[RoutePoint]) -> str:
    """Fixed-width stdout table of every evaluated configuration."""
    front_set = set(front)
    header = (
        f"{'router':<22} {'thresh':>7} {'strong%':>8} {'$/query':>12} "
        f"{'quality':>8} {'pareto':>7}"
    )
    lines = [header, "-" * len(header)]
    for p in points:
        thresh = f"{p.threshold:.2f}" if p.threshold is not None else "—"
        lines.append(
            f"{p.router:<22} {thresh:>7} {p.strong_fraction * 100:>7.1f}% "
            f"{p.cost_per_query:>12.6f} {p.mean_quality:>8.4f} "
            f"{'*' if p in front_set else '':>7}"
        )
    return "\n".join(lines)
