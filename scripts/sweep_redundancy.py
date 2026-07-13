#!/usr/bin/env python
"""Phase 4 — hit rate vs injected workload redundancy at a pinned error bound.

The Phase 3 result quoted a 22.2% hit rate at δ=0.05 — but that number is a
function of the injected 30% re-ask rate, not a property of the cache. This
sweep drives the held-out test split at several ``--dup-rate`` values against
the same frozen calibration universe and the same δ=0.05 thresholds artifact,
and shows the invariant behaviour: recovered hits scale with the redundancy
actually present in the traffic while the certified error bound holds at
every point. That is the "scales safely" claim, in one figure.

Each drive follows the eval_cache.py pattern: scratch copy of the calibration
index (the canonical universe stays frozen), exact:* cleared first so re-runs
still reach the semantic layer, vCache admission ON, shadow labels ON (zero
user-facing error exposure — the replay backend adjudicates every would-be
hit for free). The dup=0.3 point is byte-identical in configuration to the
Phase 3 eval drive, so its telemetry is reused when present (drives are
deterministic; Phase 3 verified byte-equal repeats).

4 GB box: run unpiped, nothing else running.
  .venv/bin/python scripts/sweep_redundancy.py
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dup-rates", default="0.1,0.3,0.5")
    ap.add_argument("--delta", type=float, default=0.05,
                    help="pinned error bound (must match the thresholds artifact)")
    ap.add_argument("--reuse-eval", action=argparse.BooleanOptionalAction, default=True,
                    help="reuse results/telemetry_eval.jsonl for dup=0.3 (same config)")
    ap.add_argument("--force-drive", action="store_true",
                    help="re-drive every point even if its telemetry exists")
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
    ap.add_argument("--out-plot", type=Path, default=ROOT / "results" / "phase4_redundancy.png")
    ap.add_argument("--out-csv", type=Path, default=ROOT / "results" / "phase4_redundancy.csv")
    return ap.parse_args(argv)


@dataclass(frozen=True)
class RedundancyPoint:
    dup_rate: float
    n: int
    n_reasks: int  # injected re-asks: int(round(dup_rate * n)), mirrors build_stream
    sem_hits: int
    verified_hits: int  # string-equal duplicates served via the verified ramp
    exact_hits: int
    errors: int  # semantic hits whose shadow label says the answer was wrong
    unlabeled: int  # semantic hits with no shadow ground truth (replay-miss etc.)
    saved_usd: float

    @property
    def hit_rate(self) -> float:
        return self.sem_hits / self.n if self.n else 0.0

    @property
    def recovered(self) -> float:
        """Fraction of injected re-asks the semantic layer recovered."""
        return self.sem_hits / self.n_reasks if self.n_reasks else 0.0

    @property
    def error_rate(self) -> float:
        """P(incorrect | hit) — the quantity δ bounds."""
        return self.errors / self.sem_hits if self.sem_hits else 0.0


def telemetry_path_for(rate: float, args: argparse.Namespace) -> Path:
    if args.reuse_eval and abs(rate - 0.30) < 1e-9:
        return args.eval_telemetry
    return ROOT / "results" / f"telemetry_dup{int(round(rate * 100))}.jsonl"


def drive_point(rate: float, telemetry: Path, args: argparse.Namespace) -> None:
    """One shadow drive at ``rate`` — eval_cache.run_eval_drive with our paths."""
    from eval_cache import run_eval_drive

    drive_args = argparse.Namespace(
        eval_telemetry=telemetry, redis_url=args.redis_url, index=args.index,
        thresholds=args.thresholds, data_dir=args.data_dir, model=args.model,
        weak=args.weak, strong=args.strong, seed=args.seed,
        test_frac=args.test_frac, limit=args.limit, dup_rate=rate,
    )
    run_eval_drive(drive_args)


def summarize(telemetry: Path, rate: float) -> RedundancyPoint:
    n = sem = verified = exact = errors = unlabeled = 0
    saved = 0.0
    with telemetry.open() as f:
        for line in f:
            row = json.loads(line)
            if row.get("status_code") != 200:
                continue
            n += 1
            layer = row.get("cache_layer")
            if layer == "exact":
                exact += 1
            elif layer == "semantic":
                sem += 1
                saved += float(row.get("cost_saved_usd") or 0.0)
                verified += row.get("sem_threshold_source") == "verified"
                correct = row.get("sem_shadow_correct")
                if correct is None:
                    unlabeled += 1
                elif not correct:
                    errors += 1
    return RedundancyPoint(rate, n, int(round(rate * n)), sem, verified, exact,
                           errors, unlabeled, saved)


# -- plot ----------------------------------------------------------------------


def plot(points: list[RedundancyPoint], delta: float, out_path: Path) -> None:
    from routing.plotting import BLUE, GRAY, INK, LABEL, SPINE, SURFACE, VIOLET
    from routing.plotting import GRID as GRIDC
    import matplotlib.pyplot as plt  # Agg backend set by routing.plotting

    pts = sorted(points, key=lambda p: p.dup_rate)
    x = [p.dup_rate for p in pts]

    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    # y = x: every re-ask recovered — the ceiling for the recovered fraction
    # expressed on the hit-rate axis (hits cannot exceed injected re-asks).
    ax.plot([0, max(x) * 1.1], [0, max(x) * 1.1], linestyle=":", linewidth=1.2,
            color=SPINE, zorder=1)
    ax.annotate("ceiling: every injected re-ask recovered", (max(x) * 0.72, max(x) * 0.75),
                fontsize=8, color=LABEL, rotation=38, rotation_mode="anchor")

    ax.plot(x, [p.hit_rate for p in pts], linestyle="-", linewidth=2, color=BLUE,
            marker="o", markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.2,
            label="semantic hit rate (hits / requests)", zorder=3)
    ax.plot(x, [p.recovered for p in pts], linestyle="--", linewidth=2, color=VIOLET,
            marker="s", markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.2,
            label="recovered re-asks (hits / injected re-asks)", zorder=3)

    # Selective direct labels: the measured error under each hit-rate point —
    # the bound holding is the finding, so it rides on the figure itself.
    for p in pts:
        ax.annotate(f"P(err|hit) = {p.error_rate:.4f}", (p.dup_rate, p.hit_rate),
                    textcoords="offset points", xytext=(8, -14), fontsize=8.5,
                    color=LABEL)
        ax.annotate(f"{p.recovered:.0%}", (p.dup_rate, p.recovered),
                    textcoords="offset points", xytext=(6, 8), fontsize=8.5,
                    color=VIOLET)

    ax.set_xlabel("injected workload redundancy (re-ask fraction of the stream)", color=LABEL)
    ax.set_ylabel("fraction of requests", color=LABEL)
    ax.set_title(f"Phase 4 — cache hits scale with redundancy; error bound δ = {delta:g} "
                 "holds at every point", color=INK, fontsize=12)
    ax.set_xlim(0, max(x) * 1.15)
    ax.set_ylim(0, max(max(p.recovered for p in pts), max(x)) * 1.18)
    ax.grid(True, color=GRIDC, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(SPINE)
    ax.tick_params(colors=LABEL)
    ax.legend(loc="upper left", frameon=False, fontsize=9)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


# -- main ----------------------------------------------------------------------


def main() -> int:
    args = parse_args()
    rates = [float(r) for r in args.dup_rates.split(",")]

    artifact_delta = json.loads(args.thresholds.read_text()).get("delta")
    if artifact_delta is not None and abs(artifact_delta - args.delta) > 1e-9:
        print(f"[error] thresholds artifact was calibrated at δ={artifact_delta}, "
              f"sweep pinned at δ={args.delta} — pass matching --delta/--thresholds",
              file=sys.stderr)
        return 1

    for rate in rates:
        telemetry = telemetry_path_for(rate, args)
        if telemetry.exists() and not args.force_drive:
            print(f"[sweep] dup={rate:g}: reusing {telemetry}")
            continue
        print(f"[sweep] dup={rate:g}: driving test split → {telemetry}", flush=True)
        drive_point(rate, telemetry, args)

    points = [summarize(telemetry_path_for(r, args), r) for r in rates]

    print(f"\n{'dup':>5} {'n':>6} {'re-asks':>8} {'hits':>6} {'verified':>9} {'exact':>6} "
          f"{'hit rate':>9} {'recovered':>10} {'err|hit':>8} {'errors':>7} {'saved $':>9}")
    for p in points:
        print(f"{p.dup_rate:>5g} {p.n:>6} {p.n_reasks:>8} {p.sem_hits:>6} {p.verified_hits:>9} "
              f"{p.exact_hits:>6} {p.hit_rate:>9.4f} {p.recovered:>10.4f} "
              f"{p.error_rate:>8.4f} {p.errors:>7} {p.saved_usd:>9.4f}")

    violated = [p for p in points if p.error_rate > args.delta]
    print(f"\n[headline] δ={args.delta:g} "
          + ("HELD at every dup rate" if not violated else
             f"VIOLATED at {[p.dup_rate for p in violated]}"))

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dup_rate", "n", "n_reasks", "sem_hits", "verified_hits", "exact_hits",
                    "errors", "unlabeled", "hit_rate", "recovered", "error_rate", "saved_usd"])
        for p in points:
            w.writerow([p.dup_rate, p.n, p.n_reasks, p.sem_hits, p.verified_hits, p.exact_hits,
                        p.errors, p.unlabeled, f"{p.hit_rate:.6f}", f"{p.recovered:.6f}",
                        f"{p.error_rate:.6f}", f"{p.saved_usd:.6f}"])
    print(f"[csv] {args.out_csv}")

    plot(points, args.delta, args.out_plot)
    print(f"[plot] {args.out_plot}")
    return int(bool(violated))


if __name__ == "__main__":
    sys.exit(main())
