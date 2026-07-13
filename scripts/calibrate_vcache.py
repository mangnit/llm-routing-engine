#!/usr/bin/env python
"""Phase 3 — offline vCache threshold calibration (spec §2.3 upgrade).

Parses shadow-labeled telemetry (produced by scripts/drive_cache_workload.py),
learns a per-entry admission threshold for every semantic-cache entry that
maximizes hit rate subject to the error bound P(incorrect hit) ≤ δ, and writes
the artifact the gateway serves from.

The math (routing/vcache.py): per entry, the region [t, 1] is admitted iff its
Clopper–Pearson one-sided 95% upper bound on the error rate is ≤ δ; the
smallest certified t wins. Entries with too little history pool into k-means
neighborhoods; anything uncertifiable falls back to a conservative static
θ_safe. All of it happens here, offline — the gateway does one dict lookup.

Outputs:
  artifacts/cache_thresholds.json   {delta, conf, fallback, stats, source, entries}

Run with the project venv:
  .venv/bin/python scripts/calibrate_vcache.py --delta 0.05
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from routing.vcache import CalibrationResult, calibrate, parse_observations


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--telemetry", type=Path, default=ROOT / "results" / "telemetry.jsonl")
    ap.add_argument("--index", type=Path, default=ROOT / "data" / "semantic_cache_calib.faiss",
                    help="FAISS index of the cache universe the telemetry was recorded against")
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts" / "cache_thresholds.json")
    ap.add_argument("--delta", type=float,
                    default=float(os.environ.get("GATEWAY_VCACHE_DELTA", "0.05")),
                    help="error bound δ: max P(incorrect hit) (default GATEWAY_VCACHE_DELTA or 0.05)")
    ap.add_argument("--conf", type=float, default=0.95, help="confidence of the CP upper bound")
    ap.add_argument("--n-min", type=int, default=30,
                    help="min observations for an entry-level threshold")
    ap.add_argument("--clusters", type=int, default=-1,
                    help="k-means neighborhood pooling: -1 = off (default; cluster regions "
                    "did not survive train→test shift), 0 = auto k, >0 = fixed k")
    ap.add_argument("--fallback", type=float, default=0.99,
                    help="conservative static threshold when no region certifies")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args(argv)


def load_index_entries(index_path: Path) -> tuple[list[str], np.ndarray]:
    """Entry ids + aligned embedding matrix from the persisted gateway index."""
    import faiss

    ids_path = index_path.with_suffix(index_path.suffix + ".ids.json")
    index = faiss.read_index(str(index_path))
    ids = json.loads(ids_path.read_text())
    if index.ntotal != len(ids):
        raise RuntimeError(f"index/ids mismatch: {index.ntotal} vectors vs {len(ids)} ids")
    vecs = index.reconstruct_n(0, index.ntotal)
    return ids, np.asarray(vecs, dtype=np.float32)


def fit_summary(result: CalibrationResult,
                observations: dict[str, tuple[np.ndarray, np.ndarray]],
                static_theta: float = 0.90) -> None:
    """In-sample fit over the thresholds' own band (sim < 1.0 — the identity
    bucket is served by the verified-duplicate ramp and excluded here)."""

    def score(bound_of) -> tuple[int, int, int]:
        n = hits = errors = 0
        for eid, (sims, correct) in observations.items():
            b = bound_of(eid)
            admit = sims >= b
            n += len(sims)
            hits += int(admit.sum())
            errors += int((admit & ~correct).sum())
        return n, hits, errors

    for label, bound_of in (
        (f"thresholds δ={result.delta} (sim<1 band)",
         lambda e: result.thresholds.get(e, result.fallback)),
        (f"static θ={static_theta} (same band)", lambda e: static_theta),
    ):
        n, hits, errors = score(bound_of)
        err_rate = errors / hits if hits else 0.0
        print(f"[fit] {label:<34} hit rate {hits / n:7.4f}  "
              f"error rate among hits {err_rate:7.4f}  ({errors}/{hits} incorrect)")


def threshold_histogram(thresholds: dict[str, float], width: int = 50) -> None:
    if not thresholds:
        return
    vals = np.array(list(thresholds.values()))
    edges = np.arange(0.5, 1.0001, 0.05)
    counts, _ = np.histogram(vals, bins=edges)
    peak = counts.max() or 1
    print("[hist] calibrated thresholds:")
    for lo, hi, c in zip(edges[:-1], edges[1:], counts):
        bar = "#" * int(round(width * c / peak))
        print(f"       [{lo:.2f}, {hi:.2f})  {c:6d}  {bar}")


def main() -> int:
    args = parse_args()

    obs, meta = parse_observations(args.telemetry)
    print(f"[telemetry] {meta['rows_used']} labeled shadow rows "
          f"({meta['rows_identity_bucket']} in the sim=1.0 identity bucket → verified-duplicate "
          f"ramp, not thresholds; {meta['rows_skipped']} skipped) over {len(obs)} distinct "
          f"entries from {args.telemetry}")
    if not obs:
        print("[error] no shadow-labeled rows — run scripts/drive_cache_workload.py first",
              file=sys.stderr)
        return 1

    if args.index.exists():
        entry_ids, entry_vecs = load_index_entries(args.index)
        print(f"[index] {len(entry_ids)} cache entries from {args.index}")
    else:
        print(f"[index] WARNING: {args.index} missing — entry-level thresholds only, "
              "no neighborhood pooling")
        entry_ids, entry_vecs = list(obs), None

    result = calibrate(
        obs, entry_ids, entry_vecs,
        delta=args.delta, conf=args.conf, n_min=args.n_min,
        n_clusters=args.clusters, fallback=args.fallback, seed=args.seed,
    )
    s = result.stats
    fb = (f"certified fallback {result.fallback:.6f}" if s["fallback_certified"]
          else "fallback NOT certified — semantic admission disabled for unmapped entries")
    print(f"[calibrate] δ={args.delta} conf={args.conf}: "
          f"{s['entries_entry_level']} entry-level + {s['entries_cluster_level']} cluster-level "
          f"thresholds; {s['entries_fallback']} entries on {fb} "
          f"({s['clusters_certified']}/{s['clusters']} clusters certified)")
    threshold_histogram(result.thresholds)
    fit_summary(result, obs)

    artifact = result.to_artifact()
    artifact.update({
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "telemetry": str(args.telemetry),
        "index": str(args.index),
        "rows": meta,
    })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(artifact), encoding="utf-8")
    print(f"[artifact] wrote {len(result.thresholds)} thresholds → {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
