#!/usr/bin/env python
"""Phase 0 — offline routing simulation on RouterBench.

Loads the RouterBench 0-shot outcomes (downloading on first run), evaluates the
three baselines (always-weak, always-strong, random mix), a trivial
prompt-length threshold router, and the oracle upper bounds, then prints a
summary table and saves the first cost/quality Pareto figure.

Run with the project venv: .venv/bin/python run_phase0.py
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

import numpy as np

from routing.data import build_dataset, discover_schema, ensure_dataset, load_frame, select_pair
from routing.metrics import (
    RoutePoint,
    evaluate_at,
    oracle_all,
    oracle_pair,
    pareto_front,
    summary_table,
    sweep,
)
from routing.plotting import plot_pareto
from routing.routers import AlwaysStrong, AlwaysWeak, PromptLengthRouter, RandomRouter

ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "phase0_pareto.png")
    ap.add_argument("--weak", default="mistral-7b", help="substring hint for the weak model")
    ap.add_argument("--strong", default="gpt-4", help="substring hint for the strong model")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-thresholds", type=int, default=21)
    ap.add_argument("--log-x", action="store_true", help="log-scale the cost axis")
    return ap.parse_args()


def sanity_check(
    weak: RoutePoint,
    strong: RoutePoint,
    o_pair: RoutePoint,
    o_all: RoutePoint,
    random_sweep: list[RoutePoint],
) -> None:
    """Fail loudly if the data violates the premises of the whole experiment."""
    eps = 1e-9
    assert strong.mean_quality > weak.mean_quality, (
        f"strong quality {strong.mean_quality:.4f} ≤ weak {weak.mean_quality:.4f}"
    )
    assert strong.cost_per_query > weak.cost_per_query, (
        f"strong cost {strong.cost_per_query:.6f} ≤ weak {weak.cost_per_query:.6f}"
    )
    assert o_all.mean_quality >= o_pair.mean_quality - eps, "oracle-all below oracle-pair"
    assert o_pair.mean_quality >= strong.mean_quality - eps, "pair oracle below always-strong"
    assert random_sweep[0].strong_fraction == 1.0, "random sweep at t=0 should be all-strong"
    assert random_sweep[-1].strong_fraction < 0.01, "random sweep at t=1 should be ~all-weak"
    print("[sanity] all checks passed")


def main() -> int:
    args = parse_args()

    pkl_path = ensure_dataset(args.data_dir)
    df = load_frame(pkl_path)
    models = discover_schema(df)
    weak_name, strong_name = select_pair(df, models, args.weak, args.strong)
    ds = build_dataset(df, models, weak_name, strong_name)

    thresholds = np.linspace(0.0, 1.0, args.n_thresholds)
    p_weak = dataclasses.replace(evaluate_at(AlwaysWeak(), ds, 0.5), threshold=None)
    p_strong = dataclasses.replace(evaluate_at(AlwaysStrong(), ds, 0.5), threshold=None)
    random_sweep = sweep(RandomRouter(args.seed), ds, thresholds)
    threshold_sweep = sweep(PromptLengthRouter(), ds, thresholds)
    o_pair = oracle_pair(ds)
    o_all = oracle_all(ds)

    sanity_check(p_weak, p_strong, o_pair, o_all, random_sweep)

    achievable = [p_weak, p_strong, *random_sweep, *threshold_sweep]
    front = pareto_front(achievable)

    print()
    print(summary_table([p_weak, p_strong, o_pair, o_all, *random_sweep, *threshold_sweep], front))
    print(f"\n[pareto] {len(front)} of {len(achievable)} achievable points are non-dominated")

    target = 0.95 * p_strong.mean_quality
    candidates = [p for p in front if p.mean_quality >= target]
    if candidates:
        best = min(candidates, key=lambda p: p.cost_per_query)
        thresh = f" @ t={best.threshold:.2f}" if best.threshold is not None else ""
        print(
            f"[headline] '{best.router}'{thresh}: "
            f"{best.mean_quality / p_strong.mean_quality:.1%} of always-strong quality "
            f"at {best.cost_per_query / p_strong.cost_per_query:.1%} of its cost"
        )

    plot_pareto(
        threshold_sweep=threshold_sweep,
        random_sweep=random_sweep,
        always_weak=p_weak,
        always_strong=p_strong,
        oracles=[o_pair, o_all],
        front=front,
        weak_name=ds.weak_name,
        strong_name=ds.strong_name,
        out_path=args.out,
        log_x=args.log_x,
    )
    print(f"[plot] saved {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
