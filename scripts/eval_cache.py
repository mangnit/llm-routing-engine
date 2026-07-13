#!/usr/bin/env python
"""Phase 3 — cache ablation: adaptive per-entry thresholds (vCache) vs static θ.

Drives the held-out TEST split through the gateway in shadow mode against the
calibrated cache universe (thresholds were calibrated on train+val telemetry
only — no leakage), then sweeps admission policies counterfactually over the
recorded observations:

- static global θ grid — the Phase 1 baseline family, **θ=0.90 highlighted**
- adaptive per-entry thresholds recalibrated at a δ grid — **δ=0.05 highlighted**

Every recorded observation carries (nearest entry, sim, response-equivalence
correctness), so any admission policy can be scored on the same stream: a hit
is `sim ≥ bound(entry)`, an error is an admitted-but-incorrect hit, and the
avoided cost is the fresh-call cost the hit would have saved.

Honest caveats: the sweep is counterfactual from one shadow
pass — cache contents are policy-dependent (admitted hits are not re-inserted),
so cross-policy divergence is bounded by the hit rate (a few %). Entries first
seen during the eval drive have no calibrated threshold and use the fallback,
which is exactly the online behavior for fresh entries.

Outputs:
  results/phase3_cache_curve.png   hit rate vs error rate (the Phase 3 deliverable)
  results/phase3_cache_curve.csv   one row per swept policy
  stdout                            summary table + headline comparison

Run with the project venv (unpiped; the drive loads torch + RouterBench):
  .venv/bin/python scripts/eval_cache.py
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from routing.vcache import calibrate, iter_shadow_rows, parse_observations


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-drive", action="store_true",
                    help="skip the test-split drive and reuse --eval-telemetry")
    ap.add_argument("--calib-telemetry", type=Path, default=ROOT / "results" / "telemetry.jsonl")
    ap.add_argument("--eval-telemetry", type=Path, default=ROOT / "results" / "telemetry_eval.jsonl")
    ap.add_argument("--index", type=Path, default=ROOT / "data" / "semantic_cache_calib.faiss")
    ap.add_argument("--thresholds", type=Path, default=ROOT / "artifacts" / "cache_thresholds.json")
    ap.add_argument("--redis-url", default="redis://localhost:6379/2")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--model", default="gpt-4-1106-preview")
    ap.add_argument("--weak", default="mistral-7b")
    ap.add_argument("--strong", default="gpt-4")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dup-rate", type=float, default=0.30,
                    help="re-ask fraction of the eval stream — match the calibration drive")
    ap.add_argument("--deltas", default="0.01,0.02,0.05,0.10,0.20")
    ap.add_argument("--thetas", default="0.80,0.85,0.875,0.90,0.925,0.95,0.97,0.99,0.995")
    ap.add_argument("--delta-headline", type=float, default=0.05)
    ap.add_argument("--theta-headline", type=float, default=0.90)
    # calibration knobs — keep identical to scripts/calibrate_vcache.py defaults
    ap.add_argument("--conf", type=float, default=0.95)
    ap.add_argument("--n-min", type=int, default=30)
    ap.add_argument("--clusters", type=int, default=-1,
                    help="-1 = no neighborhood pooling (default), 0 = auto k, >0 = fixed k")
    ap.add_argument("--fallback", type=float, default=0.99)
    ap.add_argument("--out-plot", type=Path, default=ROOT / "results" / "phase3_cache_curve.png")
    ap.add_argument("--out-csv", type=Path, default=ROOT / "results" / "phase3_cache_curve.csv")
    return ap.parse_args(argv)


# -- eval drive ---------------------------------------------------------------


def _clear_exact_namespace(redis_url: str, namespace: str = "exact") -> int:
    """Drop exact-cache keys so a re-run's requests reach the semantic layer.

    Prior eval drives left exact:* entries for the same test prompts; those
    would short-circuit at ramp [1] and produce no shadow observations.
    """
    import redis

    client = redis.Redis.from_url(redis_url)
    n = 0
    for batch in _batched(client.scan_iter(match=f"{namespace}:*", count=1000), 500):
        client.unlink(*batch)
        n += len(batch)
    return n


def _batched(it, size):
    batch = []
    for x in it:
        batch.append(x)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


def run_eval_drive(args: argparse.Namespace) -> None:
    """Shadow-drive the test split against a scratch copy of the calib index.

    The FAISS index grows during the drive (misses are cached); driving a
    temp copy keeps the canonical calibration universe frozen. New sem:*
    payloads do accrue in the Redis db — harmless garbage (nothing references
    them once the temp index is discarded).
    """
    from drive_cache_workload import drive, load_prompt_split

    from gateway.config import GatewayConfig

    if args.eval_telemetry.exists():
        args.eval_telemetry.unlink()
        print(f"[drive] removed stale {args.eval_telemetry}")
    cleared = _clear_exact_namespace(args.redis_url)
    if cleared:
        print(f"[drive] cleared {cleared} exact-cache keys in {args.redis_url}")

    prompts, _, test_idx = load_prompt_split(
        args.data_dir, args.weak, args.strong, args.seed, args.test_frac
    )
    ids_src = Path(str(args.index) + ".ids.json")
    with tempfile.TemporaryDirectory(prefix="evalcache_") as tmp:
        tmp_index = Path(tmp) / "sem.faiss"
        shutil.copy2(args.index, tmp_index)
        shutil.copy2(ids_src, Path(str(tmp_index) + ".ids.json"))
        cfg = GatewayConfig(
            redis_url=args.redis_url,
            backend="replay",
            semantic_index_path=str(tmp_index),
            telemetry_path=str(args.eval_telemetry),
            data_dir=str(args.data_dir),
            router_enabled=False,
            cascade_enabled=False,
            vcache_enabled=True,  # headline adaptive admission during the drive
            vcache_thresholds_path=str(args.thresholds),
            semcache_shadow=True,
        )
        print(f"[drive] test split: {len(test_idx)} prompts, dup_rate={args.dup_rate} "
              f"(scratch index copy in {tmp})")
        drive(cfg, prompts, test_idx, model=args.model, seed=args.seed,
              limit=args.limit, dup_rate=args.dup_rate)


# -- policy sweep -------------------------------------------------------------


@dataclass(frozen=True)
class PolicyPoint:
    family: str  # "static" | "adaptive"
    param: float  # θ or δ
    n: int
    hits: int
    errors: int
    saved_usd: float

    @property
    def hit_rate(self) -> float:
        return self.hits / self.n if self.n else 0.0

    @property
    def error_rate(self) -> float:
        """P(incorrect | hit) — the quantity δ bounds."""
        return self.errors / self.hits if self.hits else 0.0


def load_eval_rows(path: Path) -> list[tuple[str, float, bool, float, bool]]:
    """(entry_id, sim, correct, avoided fresh-call cost, verified) per labeled probe.

    ``verified`` is the gateway's verified-duplicate outcome recorded during
    the drive: the probe's text was string-equal to the matched entry's stored
    prompt. It is a property of the traffic, not of the admission policy, so
    counterfactual adaptive policies can reuse it.
    """
    rows = []
    for r in iter_shadow_rows(path):
        saved = r["cost_saved_usd"] if r.get("cache_layer") == "semantic" else r["cost_usd"]
        # 6-dp sim quantization, matching serve-time and calibration scales.
        rows.append((r["sem_entry_id"], round(float(r["sim_score"]), 6),
                     bool(r["sem_shadow_correct"]), float(saved or 0.0),
                     r.get("sem_threshold_source") == "verified"))
    return rows


def score_policy(rows, bound_of, family: str, param: float) -> PolicyPoint:
    """Adaptive = verified-duplicate ramp + calibrated thresholds on sim < 1.0;
    static = Phase 1 semantics (sim ≥ θ, identity bucket included, unverified)."""
    hits = errors = 0
    saved = 0.0
    for entry_id, sim, correct, cost, verified in rows:
        if family == "adaptive":
            admit = verified or (sim < 1.0 and sim >= bound_of(entry_id))
        else:
            admit = sim >= bound_of(entry_id)
        if admit:
            hits += 1
            saved += cost
            errors += not correct
    return PolicyPoint(family, param, len(rows), hits, errors, saved)


# -- plot ---------------------------------------------------------------------


_PLOT_MIN_HITS = 30  # error rates over fewer hits are noise — table-only


def plot_curve(static_pts: list[PolicyPoint], adaptive_pts: list[PolicyPoint],
               theta_headline: float, delta_headline: float, out_path: Path) -> None:
    from routing.plotting import BLUE, GRAY, INK, LABEL, SPINE, SURFACE
    from routing.plotting import GRID as GRIDC
    import matplotlib.pyplot as plt  # Agg backend set by routing.plotting

    dropped = [p for p in static_pts + adaptive_pts if p.hits < _PLOT_MIN_HITS]
    for p in dropped:
        print(f"[plot] {p.family} {p.param:g} has only {p.hits} hits — left off the plot")
    static_pts = [p for p in static_pts if p.hits >= _PLOT_MIN_HITS]
    adaptive_pts = [p for p in adaptive_pts if p.hits >= _PLOT_MIN_HITS]

    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    sp = sorted(static_pts, key=lambda p: p.error_rate)
    ax.plot([p.error_rate for p in sp], [p.hit_rate for p in sp],
            linestyle="--", linewidth=2, color=GRAY, marker="o", markersize=4.5,
            markeredgecolor=SURFACE, markeredgewidth=1.0,
            label="static global θ (swept)", zorder=2)

    apts = sorted(adaptive_pts, key=lambda p: p.error_rate)
    ax.plot([p.error_rate for p in apts], [p.hit_rate for p in apts],
            linestyle="-", linewidth=2, color=BLUE, marker="o", markersize=6,
            markeredgecolor=SURFACE, markeredgewidth=1.2,
            label="adaptive per-entry (vCache), δ swept", zorder=3)
    # δ labels only where they don't pile up (the certified structure barely
    # moves between nearby δ values, so points can nearly coincide)
    last_x = -1.0
    for p in apts:
        if abs(p.param - delta_headline) < 1e-9 or p.error_rate - last_x < 0.03:
            continue
        ax.annotate(f"δ={p.param:g}", (p.error_rate, p.hit_rate),
                    textcoords="offset points", xytext=(7, -10), fontsize=8, color=BLUE)
        last_x = p.error_rate

    for pts, param, marker, label, dy in (
        (static_pts, theta_headline, "D", f"θ = {theta_headline:g} (Phase 1 baseline)", -16),
        (adaptive_pts, delta_headline, "*", f"δ = {delta_headline:g} (deployed)", 10),
    ):
        head = next((p for p in pts if abs(p.param - param) < 1e-9), None)
        if head is None:
            continue
        color = GRAY if pts is static_pts else BLUE
        size = 110 if marker == "D" else 260
        ax.scatter(head.error_rate, head.hit_rate, marker=marker, s=size, color=color,
                   edgecolor=SURFACE, linewidth=1.2, zorder=5)
        ax.annotate(label, (head.error_rate, head.hit_rate),
                    textcoords="offset points", xytext=(10, dy), fontsize=9, color=LABEL)

    ax.axvline(delta_headline, color=SPINE, linewidth=1.2, linestyle=":", zorder=1)
    ax.annotate(f"error bound δ = {delta_headline:g}", (delta_headline, ax.get_ylim()[1]),
                textcoords="offset points", xytext=(5, -12), fontsize=8.5, color=LABEL)

    ax.set_xlabel("error rate among admitted hits   P(incorrect | hit)", color=LABEL)
    ax.set_ylabel("hit rate  (semantic hits / probes)", color=LABEL)
    ax.set_title("Phase 3 — semantic cache on held-out traffic: adaptive vCache vs static θ",
                 color=INK, fontsize=12)
    ax.grid(True, color=GRIDC, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(SPINE)
    ax.tick_params(colors=LABEL)
    ax.legend(loc="center", frameon=False, fontsize=9)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


# -- main ---------------------------------------------------------------------


def main() -> int:
    args = parse_args()

    if not args.no_drive:
        run_eval_drive(args)

    rows = load_eval_rows(args.eval_telemetry)
    if not rows:
        print(f"[error] no labeled shadow rows in {args.eval_telemetry}", file=sys.stderr)
        return 1
    print(f"\n[sweep] {len(rows)} labeled test-split probes from {args.eval_telemetry}")

    # Adaptive policies: recalibrate per δ from the *calibration* telemetry
    # against the canonical (frozen) index — the same inputs the artifact used.
    calib_obs, _ = parse_observations(args.calib_telemetry)
    from calibrate_vcache import load_index_entries

    entry_ids, entry_vecs = load_index_entries(args.index)

    points: list[PolicyPoint] = []
    for theta in (float(t) for t in args.thetas.split(",")):
        points.append(score_policy(rows, lambda _e, t=theta: t, "static", theta))
    for delta in (float(d) for d in args.deltas.split(",")):
        result = calibrate(calib_obs, entry_ids, entry_vecs,
                           delta=delta, conf=args.conf, n_min=args.n_min,
                           n_clusters=args.clusters, fallback=args.fallback, seed=args.seed)
        thresholds, fb = result.thresholds, result.fallback
        if abs(delta - args.delta_headline) < 1e-9 and args.thresholds.exists():
            artifact = json.loads(args.thresholds.read_text())
            if artifact["entries"] != {k: v for k, v in thresholds.items()}:
                print(f"[sweep] WARNING: recalibrated δ={delta} differs from "
                      f"{args.thresholds} — was the artifact built with other flags?")
        points.append(score_policy(
            rows, lambda e, m=thresholds, f=fb: m.get(e, f), "adaptive", delta))

    static_pts = [p for p in points if p.family == "static"]
    adaptive_pts = [p for p in points if p.family == "adaptive"]

    print(f"\n{'policy':<22} {'hit rate':>9} {'err|hit':>9} {'hits':>7} {'errors':>7} {'saved $':>10}")
    for p in points:
        name = f"{p.family} {'θ' if p.family == 'static' else 'δ'}={p.param:g}"
        print(f"{name:<22} {p.hit_rate:>9.4f} {p.error_rate:>9.4f} "
              f"{p.hits:>7} {p.errors:>7} {p.saved_usd:>10.4f}")

    head_s = next(p for p in static_pts if abs(p.param - args.theta_headline) < 1e-9)
    head_a = next(p for p in adaptive_pts if abs(p.param - args.delta_headline) < 1e-9)
    print(f"\n[headline] static θ={args.theta_headline:g}: hit rate {head_s.hit_rate:.4f} at "
          f"error rate {head_s.error_rate:.4f}")
    print(f"[headline] adaptive δ={args.delta_headline:g}: hit rate {head_a.hit_rate:.4f} at "
          f"error rate {head_a.error_rate:.4f} "
          f"(bound δ={args.delta_headline:g} {'HELD' if head_a.error_rate <= args.delta_headline else 'VIOLATED'})")

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["family", "param", "n", "hits", "errors", "hit_rate", "error_rate", "saved_usd"])
        for p in points:
            w.writerow([p.family, p.param, p.n, p.hits, p.errors,
                        f"{p.hit_rate:.6f}", f"{p.error_rate:.6f}", f"{p.saved_usd:.6f}"])
    print(f"[csv] {args.out_csv}")

    plot_curve(static_pts, adaptive_pts, args.theta_headline, args.delta_headline, args.out_plot)
    print(f"[plot] {args.out_plot}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
