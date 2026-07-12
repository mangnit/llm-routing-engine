#!/usr/bin/env python
"""Phase 2 — train the predictive router P_θ(strong ≻ weak | q) on RouterBench.

Pipeline: load outcomes → preference labels (y = 1 iff strong strictly better)
→ frozen MiniLM prompt embeddings (disk-cached) → stratified train/val/test
split → MF bilinear head trained with BCE (spec §2.1) → held-out evaluation
(AUC, α-sweep Pareto vs the Phase 0 baselines) → artifacts.

The default α is calibrated on the *validation* split (max cost saving subject
to quality ≥ --quality-retention of always-strong); the test split is reserved
for the reported metrics and the Pareto figure.

Outputs:
  artifacts/router/weights.npz   collapsed weights (w, b) — numpy-only serving
  artifacts/router/config.json   embed model, α default, metrics, split info
  artifacts/router/sweep.csv     test-split α sweep (one RoutePoint per row)
  results/phase2_router_pareto.png

Run with the project venv: .venv/bin/python scripts/train_router.py
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from routing.data import build_dataset, discover_schema, ensure_dataset, load_frame, select_pair, subset_dataset
from routing.embeddings import embed_corpus, stratified_split
from routing.learned import LearnedRouter, MFParams, auc_score, preference_labels, train_mf
from routing.metrics import RoutePoint, evaluate_at, oracle_pair, pareto_front, summary_table, sweep
from routing.plotting import plot_pareto
from routing.routers import AlwaysStrong, AlwaysWeak, RandomRouter


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--artifacts-dir", type=Path, default=ROOT / "artifacts" / "router")
    ap.add_argument("--out-plot", type=Path, default=ROOT / "results" / "phase2_router_pareto.png")
    ap.add_argument("--weak", default="mistral-7b")
    ap.add_argument("--strong", default="gpt-4")
    ap.add_argument("--embed-model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--val-frac", type=float, default=0.1, help="fraction of TRAIN held for early stopping + α calibration")
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--quality-retention", type=float, default=0.95,
                    help="α default targets this fraction of always-strong quality on the val split")
    return ap.parse_args()


def sweep_thresholds(scores: np.ndarray, n: int = 41) -> np.ndarray:
    """α grid: uniform in [0,1] plus score quantiles, so the curve is traced evenly
    in strong-fraction space even where predicted probabilities bunch up."""
    qs = np.quantile(scores, np.linspace(0.0, 1.0, n))
    return np.unique(np.round(np.concatenate([np.linspace(0.0, 1.0, n), qs]), 6))


def pick_alpha(points: list[RoutePoint], strong_quality: float, retention: float) -> RoutePoint:
    """Cheapest sweep point with quality ≥ retention × always-strong quality."""
    target = retention * strong_quality
    ok = [p for p in points if p.mean_quality >= target]
    if not ok:  # router can't hit the target — fall back to the highest-quality point
        best = max(points, key=lambda p: p.mean_quality)
        print(f"[alpha] WARNING: no α reaches {retention:.0%} of always-strong quality; "
              f"falling back to max-quality α={best.threshold}")
        return best
    return min(ok, key=lambda p: p.cost_per_query)


def load_pair_dataset(data_dir: Path, weak_hint: str, strong_hint: str):
    """Load RouterBench and build the pair dataset, freeing the raw frame on return.

    The full DataFrame holds every model's response text (~1 GB in RAM) — on
    this 4 GB box it must be out of scope before encoding starts (the first
    training run was OOM-killed holding it).
    """
    df = load_frame(ensure_dataset(data_dir))
    models = discover_schema(df)
    weak_name, strong_name = select_pair(df, models, weak_hint, strong_hint)
    return build_dataset(df, models, weak_name, strong_name), weak_name, strong_name


def main() -> int:
    args = parse_args()

    ds, weak_name, strong_name = load_pair_dataset(args.data_dir, args.weak, args.strong)
    y = preference_labels(ds)
    print(f"[labels] strong_wins rate: {y.mean():.4f} over {ds.n} queries")

    vecs = embed_corpus(ds.prompts, model_name=args.embed_model, cache_dir=args.data_dir, tag="prompts")

    # train / val / test — stratified by eval_name at both levels
    trainval_idx, test_idx = stratified_split(ds.eval_names, test_frac=args.test_frac, seed=args.seed)
    tr_rel, val_rel = stratified_split(ds.eval_names[trainval_idx], test_frac=args.val_frac, seed=args.seed + 1)
    train_idx, val_idx = trainval_idx[tr_rel], trainval_idx[val_rel]

    params, info = train_mf(
        vecs[train_idx], y[train_idx], vecs[val_idx], y[val_idx],
        embed_model=args.embed_model, rank=args.rank, epochs=args.epochs, seed=args.seed,
    )

    # -- held-out metrics --------------------------------------------------
    test_probs = params.predict(vecs[test_idx])
    test_auc = auc_score(y[test_idx].astype(bool), test_probs)
    test_acc = float(((test_probs >= 0.5) == y[test_idx].astype(bool)).mean())
    print(f"[eval] test AUC={test_auc:.4f}  acc@0.5={test_acc:.4f}  "
          f"(val AUC={info['best_val_auc']:.4f} @ epoch {info['best_epoch']})")

    # -- α calibration on val, Pareto evaluation on test --------------------
    val_ds = subset_dataset(ds, val_idx)
    val_router = LearnedRouter(params, vecs=vecs[val_idx])
    val_points = sweep(val_router, val_ds, sweep_thresholds(params.predict(vecs[val_idx])))
    val_strong = evaluate_at(AlwaysStrong(), val_ds, 0.5)
    chosen = pick_alpha(val_points, val_strong.mean_quality, args.quality_retention)
    alpha = float(chosen.threshold)
    print(f"[alpha] default α={alpha:.4f} (val: {chosen.mean_quality / val_strong.mean_quality:.1%} of "
          f"always-strong quality at {chosen.cost_per_query / val_strong.cost_per_query:.1%} of its cost, "
          f"{chosen.strong_fraction:.1%} strong traffic)")

    test_ds = subset_dataset(ds, test_idx)
    router = LearnedRouter(params, vecs=vecs[test_idx])
    learned_sweep = sweep(router, test_ds, sweep_thresholds(test_probs))
    p_weak = dataclasses.replace(evaluate_at(AlwaysWeak(), test_ds, 0.5), threshold=None)
    p_strong = dataclasses.replace(evaluate_at(AlwaysStrong(), test_ds, 0.5), threshold=None)
    random_sweep = sweep(RandomRouter(args.seed), test_ds, np.linspace(0.0, 1.0, 21))
    o_pair = oracle_pair(test_ds)
    at_alpha = evaluate_at(router, test_ds, alpha)

    achievable = [p_weak, p_strong, *random_sweep, *learned_sweep]
    front = pareto_front(achievable)
    print()
    print(summary_table([p_weak, p_strong, o_pair, at_alpha, *learned_sweep], front))
    print(f"\n[pareto] {len(front)} of {len(achievable)} achievable points non-dominated")
    print(f"[headline] learned router @ α={alpha:.4f} on TEST: "
          f"{at_alpha.mean_quality / p_strong.mean_quality:.1%} of always-strong quality "
          f"at {at_alpha.cost_per_query / p_strong.cost_per_query:.1%} of its cost "
          f"({at_alpha.strong_fraction:.1%} strong traffic)")

    # Sanity: the learned curve must dominate random at the chosen operating point.
    rnd_at = min(random_sweep, key=lambda p: abs(p.strong_fraction - at_alpha.strong_fraction))
    if at_alpha.mean_quality <= rnd_at.mean_quality:
        print("[eval] WARNING: learned router does not beat random at matched strong-fraction — investigate")

    # -- artifacts -----------------------------------------------------------
    params.save(args.artifacts_dir, extra_config={
        "kind": "mf-router",
        "weak_model": weak_name,
        "strong_model": strong_name,
        "alpha_default": alpha,
        "quality_retention_target": args.quality_retention,
        "seed": args.seed,
        "rank": info["rank"],
        "best_epoch": info["best_epoch"],
        "val_auc": info["best_val_auc"],
        "test_auc": test_auc,
        "test_acc": test_acc,
        "split": {"train": len(train_idx), "val": len(val_idx), "test": len(test_idx)},
    })
    with (args.artifacts_dir / "sweep.csv").open("w", newline="") as f:
        wtr = csv.writer(f)
        wtr.writerow(["alpha", "cost_per_query", "mean_quality", "strong_fraction"])
        for p in learned_sweep:
            wtr.writerow([p.threshold, p.cost_per_query, p.mean_quality, p.strong_fraction])
    print(f"[artifacts] saved weights + config + sweep to {args.artifacts_dir}")

    plot_pareto(
        threshold_sweep=learned_sweep,
        random_sweep=random_sweep,
        always_weak=p_weak,
        always_strong=p_strong,
        oracles=[o_pair],
        front=front,
        weak_name=weak_name,
        strong_name=strong_name,
        out_path=args.out_plot,
        threshold_label="learned MF router (α swept)",
        title=f"Phase 2 — learned router on held-out queries: {weak_name} vs {strong_name}",
    )
    print(f"[plot] saved {args.out_plot}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
