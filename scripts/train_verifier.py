#!/usr/bin/env python
"""Phase 2 — train the cascade verifier g(q, a) and calibrate the (α, τ) gates.

Requires router artifacts (run scripts/train_router.py first). Pipeline:
extract the weak model's recorded answers from RouterBench → frozen MiniLM
embeddings of query + answer (disk-cached) → MLP head on interaction features
trained against the weak model's recorded quality → joint (α, τ) grid
calibration on the validation split → held-out cascade frontier vs router-only.

The cascade shifts the frontier, so the operating point is re-picked *jointly*:
``alpha_cascade_default`` + ``tau_default`` land in the verifier config and are
what the gateway uses when the cascade is enabled (router-only α applies when
it is disabled). Same rule as the router: max cost saving subject to quality ≥
--quality-retention of always-strong, on validation only.

Outputs:
  artifacts/verifier/weights.npz  MLP head — numpy-only serving
  artifacts/verifier/config.json  τ default, joint α default, metrics
  artifacts/verifier/sweep.csv    test-split (α, τ) grid
  results/phase2_cascade_pareto.png

Run with the project venv: .venv/bin/python scripts/train_verifier.py
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from gateway.backends import _unwrap_response
from routing.cascade import evaluate_cascade, grid_sweep, pick_operating_point
from routing.data import build_dataset, discover_schema, ensure_dataset, load_frame, select_pair, subset_dataset
from routing.embeddings import embed_corpus, stratified_split
from routing.learned import LearnedRouter, MFParams, auc_score, load_json_config
from routing.metrics import evaluate_at, oracle_pair, pareto_front, sweep
from routing.plotting import BLUE, GRAY, GREEN, GRID, INK, LABEL, SPINE, SURFACE, VIOLET, YELLOW
from routing.routers import AlwaysStrong, AlwaysWeak, RandomRouter
from routing.verifier import VerifierParams, train_verifier_head, verifier_features


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--router-dir", type=Path, default=ROOT / "artifacts" / "router")
    ap.add_argument("--artifacts-dir", type=Path, default=ROOT / "artifacts" / "verifier")
    ap.add_argument("--out-plot", type=Path, default=ROOT / "results" / "phase2_cascade_pareto.png")
    ap.add_argument("--weak", default="mistral-7b")
    ap.add_argument("--strong", default="gpt-4")
    ap.add_argument("--embed-model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--grid-n", type=int, default=21, help="grid resolution per axis for the (α, τ) sweep")
    ap.add_argument("--quality-retention", type=float, default=0.95)
    return ap.parse_args()


def extract_weak_answers(df: pd.DataFrame, models: dict, weak: str, strong: str, expected_n: int) -> list[str]:
    """Weak-model answer text per kept row, filtered exactly like build_dataset."""
    qcol_w, ccol_w = models[weak]
    qcol_s, ccol_s = models[strong]
    pair = df[[qcol_w, ccol_w, qcol_s, ccol_s]].apply(pd.to_numeric, errors="coerce")
    sub = df.loc[pair.notna().all(axis=1)]
    if len(sub) != expected_n:
        raise RuntimeError(f"answer extraction rows ({len(sub)}) != dataset rows ({expected_n}) — filter drift")
    resp_col = f"{weak}|model_response"
    if resp_col not in sub.columns:
        raise RuntimeError(f"missing column {resp_col!r}")
    return [_unwrap_response(r) for r in sub[resp_col].tolist()]


def grid_axes(values: np.ndarray, n: int) -> np.ndarray:
    """Quantile-spaced thresholds (plus the [0, 1] endpoints) for even coverage."""
    qs = np.quantile(values, np.linspace(0.0, 1.0, n))
    return np.unique(np.round(np.concatenate([[0.0, 1.0], qs]), 6))


def plot_cascade(*, router_points, cascade_front, random_points, p_weak, p_strong, o_pair,
                 chosen, weak_name, strong_name, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    rs = sorted(random_points, key=lambda p: p.cost_per_query)
    ax.plot([p.cost_per_query for p in rs], [p.mean_quality for p in rs],
            "--", linewidth=2, color=GRAY, marker="o", markersize=3.5,
            label="random mix", zorder=2)

    rp = sorted(router_points, key=lambda p: p.cost_per_query)
    ax.plot([p.cost_per_query for p in rp], [p.mean_quality for p in rp],
            "-", linewidth=2, color=BLUE, marker="o", markersize=5,
            markeredgecolor=SURFACE, markeredgewidth=1.0,
            label="router only (α swept)", zorder=3)

    cf = sorted(cascade_front, key=lambda p: p.cost_per_query)
    ax.plot([p.cost_per_query for p in cf], [p.mean_quality for p in cf],
            "-", linewidth=2.2, color=VIOLET, marker="s", markersize=4.5,
            markeredgecolor=SURFACE, markeredgewidth=1.0,
            label="router + cascade Pareto front ((α, τ) grid)", zorder=4)

    for point, color, label, dy in ((p_weak, YELLOW, f"always-weak\n({weak_name})", -14),
                                    (p_strong, GREEN, f"always-strong\n({strong_name})", -18)):
        ax.scatter(point.cost_per_query, point.mean_quality, marker="D", s=90,
                   color=color, edgecolor=SURFACE, linewidth=1.2, zorder=5)
        ax.annotate(label, (point.cost_per_query, point.mean_quality),
                    textcoords="offset points", xytext=(8, dy), fontsize=8.5, color=LABEL)

    ax.scatter(o_pair.cost_per_query, o_pair.mean_quality, marker="*", s=220,
               color=INK, edgecolor=SURFACE, linewidth=1.0, zorder=5)
    ax.annotate("oracle (pair) — upper bound", (o_pair.cost_per_query, o_pair.mean_quality),
                textcoords="offset points", xytext=(8, 6), fontsize=8.5, color=INK)

    ax.scatter(chosen.cost_per_query, chosen.mean_quality, facecolors="none",
               edgecolors=INK, s=180, linewidth=1.6, zorder=6,
               label=f"deployed gate (α={chosen.alpha:.2f}, τ={chosen.tau:.2f})")

    ax.set_xlabel("cost per query (USD)", color=LABEL)
    ax.set_ylabel("mean quality (RouterBench score)", color=LABEL)
    ax.set_title(f"Phase 2 — route-then-cascade on held-out queries: {weak_name} vs {strong_name}",
                 color=INK, fontsize=12)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(SPINE)
    ax.tick_params(colors=LABEL)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def load_pair_dataset_with_answers(data_dir: Path, weak_hint: str, strong_hint: str):
    """Dataset + weak-model answer texts; the ~1 GB raw frame is freed on return
    (this box has 4 GB RAM — holding it through encoding gets OOM-killed)."""
    df = load_frame(ensure_dataset(data_dir))
    models = discover_schema(df)
    weak_name, strong_name = select_pair(df, models, weak_hint, strong_hint)
    ds = build_dataset(df, models, weak_name, strong_name)
    answers = extract_weak_answers(df, models, weak_name, strong_name, ds.n)
    return ds, answers, weak_name, strong_name


def main() -> int:
    args = parse_args()

    router_params = MFParams.load(args.router_dir)
    router_config = load_json_config(args.router_dir)

    ds, answers, weak_name, strong_name = load_pair_dataset_with_answers(args.data_dir, args.weak, args.strong)

    q_soft = np.clip(ds.weak_quality, 0.0, 1.0)
    q_bin = q_soft >= 0.5
    print(f"[labels] weak-correct rate (quality ≥ 0.5): {q_bin.mean():.4f}")

    v_q = embed_corpus(ds.prompts, model_name=args.embed_model, cache_dir=args.data_dir, tag="prompts")
    v_a = embed_corpus(answers, model_name=args.embed_model, cache_dir=args.data_dir, tag="weak_answers")
    feats = verifier_features(v_q, v_a)

    # identical seeds → identical split to train_router.py
    trainval_idx, test_idx = stratified_split(ds.eval_names, test_frac=args.test_frac, seed=args.seed)
    tr_rel, val_rel = stratified_split(ds.eval_names[trainval_idx], test_frac=args.val_frac, seed=args.seed + 1)
    train_idx, val_idx = trainval_idx[tr_rel], trainval_idx[val_rel]

    params, info = train_verifier_head(
        feats[train_idx], q_soft[train_idx], feats[val_idx], q_soft[val_idx],
        embed_model=args.embed_model, hidden=args.hidden, epochs=args.epochs, seed=args.seed,
    )

    test_scores = params.score(v_q[test_idx], v_a[test_idx])
    test_auc = auc_score(q_bin[test_idx], test_scores)
    print(f"[eval] verifier test AUC={test_auc:.4f} (val AUC={info['best_val_auc']:.4f} @ epoch {info['best_epoch']})")

    # -- joint (α, τ) calibration on val ------------------------------------
    val_ds = subset_dataset(ds, val_idx)
    val_probs = router_params.predict(v_q[val_idx])
    val_g = params.score(v_q[val_idx], v_a[val_idx])
    val_grid = grid_sweep(val_ds, val_probs, val_g,
                          grid_axes(val_probs, args.grid_n), grid_axes(val_g, args.grid_n))
    val_strong = evaluate_at(AlwaysStrong(), val_ds, 0.5)
    chosen_val = pick_operating_point(val_grid, val_strong.mean_quality, args.quality_retention)
    alpha_c, tau = chosen_val.alpha, chosen_val.tau
    print(f"[gate] joint default α={alpha_c:.4f}, τ={tau:.4f} "
          f"(val: {chosen_val.mean_quality / val_strong.mean_quality:.1%} of always-strong quality "
          f"at {chosen_val.cost_per_query / val_strong.cost_per_query:.1%} of its cost; "
          f"escalation rate {chosen_val.escalation_rate:.1%})")

    # -- held-out evaluation --------------------------------------------------
    test_ds = subset_dataset(ds, test_idx)
    test_probs = router_params.predict(v_q[test_idx])
    test_grid = grid_sweep(test_ds, test_probs, test_scores,
                           grid_axes(test_probs, args.grid_n), grid_axes(test_scores, args.grid_n))
    cascade_front = pareto_front(test_grid)
    at_gate = evaluate_cascade(test_ds, test_probs, test_scores, alpha_c, tau)

    p_weak = evaluate_at(AlwaysWeak(), test_ds, 0.5)
    p_strong = evaluate_at(AlwaysStrong(), test_ds, 0.5)
    o_pair = oracle_pair(test_ds)
    router_only = sweep(LearnedRouter(router_params, vecs=v_q[test_idx]), test_ds,
                        grid_axes(test_probs, 2 * args.grid_n))
    random_sweep = sweep(RandomRouter(args.seed), test_ds, np.linspace(0.0, 1.0, 21))
    router_alpha = float(router_config.get("alpha_default", 0.5))
    router_at_alpha = evaluate_at(LearnedRouter(router_params, vecs=v_q[test_idx]), test_ds, router_alpha)

    print(f"\n[headline] TEST @ deployed gates (α={alpha_c:.4f}, τ={tau:.4f}):")
    print(f"  router+cascade : {at_gate.mean_quality / p_strong.mean_quality:.1%} of always-strong quality "
          f"at {at_gate.cost_per_query / p_strong.cost_per_query:.1%} of its cost "
          f"(strong traffic {at_gate.strong_fraction:.1%}, escalation {at_gate.escalation_rate:.1%})")
    print(f"  router only @ α={router_alpha:.4f}: {router_at_alpha.mean_quality / p_strong.mean_quality:.1%} quality "
          f"at {router_at_alpha.cost_per_query / p_strong.cost_per_query:.1%} cost "
          f"(strong traffic {router_at_alpha.strong_fraction:.1%})")

    # -- artifacts -------------------------------------------------------------
    params.save(args.artifacts_dir, extra_config={
        "kind": "cascade-verifier",
        "weak_model": weak_name,
        "strong_model": strong_name,
        "tau_default": float(tau),
        "alpha_cascade_default": float(alpha_c),
        "quality_retention_target": args.quality_retention,
        "seed": args.seed,
        "hidden": info["hidden"],
        "best_epoch": info["best_epoch"],
        "val_auc": info["best_val_auc"],
        "test_auc": test_auc,
        "split": {"train": len(train_idx), "val": len(val_idx), "test": len(test_idx)},
    })
    with (args.artifacts_dir / "sweep.csv").open("w", newline="") as f:
        wtr = csv.writer(f)
        wtr.writerow(["alpha", "tau", "cost_per_query", "mean_quality",
                      "strong_fraction", "routed_strong_fraction", "escalation_rate"])
        for p in test_grid:
            wtr.writerow([p.alpha, p.tau, p.cost_per_query, p.mean_quality,
                          p.strong_fraction, p.routed_strong_fraction, p.escalation_rate])
    print(f"[artifacts] saved weights + config + sweep to {args.artifacts_dir}")

    plot_cascade(
        router_points=router_only, cascade_front=cascade_front, random_points=random_sweep,
        p_weak=p_weak, p_strong=p_strong, o_pair=o_pair, chosen=at_gate,
        weak_name=weak_name, strong_name=strong_name, out_path=args.out_plot,
    )
    print(f"[plot] saved {args.out_plot}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
