#!/usr/bin/env python
"""Phase 3 — drive a labeled cache workload through the real gateway.

Replays a seeded stream of RouterBench prompts through the gateway in-process
(ASGI TestClient, replay backend — zero API spend) with shadow labeling ON, so
every telemetry row records the nearest semantic-cache neighbor, its cosine
similarity, and whether serving that neighbor's answer would have been
response-equivalent to a fresh model call. That telemetry is exactly what
``scripts/calibrate_vcache.py`` consumes.

Isolation:
- Router/cascade are OFF (existing ablation flags) — cache behavior only.
- vCache admission is OFF by default: the drive serves the static-θ Phase 1
  baseline while shadow fields observe the full similarity range regardless
  of admission (no user-facing error exposure). ``--vcache`` turns calibrated
  admission on (used by the eval drive).
- A dedicated cache universe — Redis db 2 + its own FAISS index — keeps the
  dev gateway state (db 0, data/semantic_cache.faiss) untouched.

Splits are byte-identical to the Phase 2 trainers (stratified by eval_name,
seed 42): calibrate on ``--split trainval``, evaluate on ``--split test``.

4 GB box: run unpiped, nothing else running (torch + the RouterBench frame).
  .venv/bin/python scripts/drive_cache_workload.py --fresh
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gateway.config import GatewayConfig

DEFAULT_REDIS_URL = "redis://localhost:6379/2"
DEFAULT_INDEX = ROOT / "data" / "semantic_cache_calib.faiss"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=["trainval", "test", "all"], default="trainval")
    ap.add_argument("--limit", type=int, default=0, help="cap the stream length (0 = full split)")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--redis-url", default=DEFAULT_REDIS_URL)
    ap.add_argument("--index-path", type=Path, default=DEFAULT_INDEX)
    ap.add_argument("--telemetry-out", type=Path, default=ROOT / "results" / "telemetry.jsonl")
    ap.add_argument("--model", default="gpt-4-1106-preview", help="requested model (replay-resolved)")
    ap.add_argument("--weak", default="mistral-7b")
    ap.add_argument("--strong", default="gpt-4")
    ap.add_argument("--seed", type=int, default=42, help="split seed AND stream-order seed")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--dup-rate", type=float, default=0.0,
                    help="fraction of the stream that re-asks earlier prompts (Zipf-popular, "
                    "jittered temperature so the exact cache misses on key — the redundancy "
                    "a semantic cache exists to monetize; 0 = every prompt unique)")
    ap.add_argument("--vcache", action="store_true",
                    help="serve with calibrated per-entry thresholds (default: static θ)")
    ap.add_argument("--thresholds", type=Path, default=ROOT / "artifacts" / "cache_thresholds.json")
    ap.add_argument("--fresh", action="store_true",
                    help="flush the calib Redis db and delete the calib index + telemetry file first")
    return ap.parse_args(argv)


def load_prompt_split(
    data_dir: Path, weak: str, strong: str, seed: int, test_frac: float
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """RouterBench prompts + the Phase 2 trainval/test index split.

    Same pair/build/split calls as scripts/train_router.py so indices match;
    the raw frame (~1 GB of response text) goes out of scope on return.
    """
    from routing.data import build_dataset, discover_schema, ensure_dataset, load_frame, select_pair
    from routing.embeddings import stratified_split

    df = load_frame(ensure_dataset(data_dir))
    models = discover_schema(df)
    weak_name, strong_name = select_pair(df, models, weak, strong)
    ds = build_dataset(df, models, weak_name, strong_name)
    del df
    trainval_idx, test_idx = stratified_split(ds.eval_names, test_frac=test_frac, seed=seed)
    return ds.prompts, trainval_idx, test_idx


def make_config(args: argparse.Namespace) -> GatewayConfig:
    return GatewayConfig(
        redis_url=args.redis_url,
        backend="replay",
        semantic_index_path=str(args.index_path),
        telemetry_path=str(args.telemetry_out),
        data_dir=str(args.data_dir),
        router_enabled=False,
        cascade_enabled=False,
        vcache_enabled=args.vcache,
        vcache_thresholds_path=str(args.thresholds),
        semcache_shadow=True,
    )


def build_stream(
    indices: np.ndarray, rng: np.random.Generator, dup_rate: float, limit: int = 0
) -> list[tuple[int, float | None]]:
    """Seeded request stream: (prompt_idx, temperature).

    With ``dup_rate`` > 0, that fraction of the stream re-asks prompts already
    sent earlier (popularity ~ Zipf: a few hot queries dominate, the realistic
    shape of production re-ask traffic). Re-asks carry a jittered temperature,
    so the exact cache misses on key and the semantic layer has to catch them.
    Fresh sends carry no temperature — total stream length stays len(indices)
    (or ``limit``), so runtime is comparable at any dup rate.
    """
    order = indices[rng.permutation(len(indices))]
    total = limit or len(order)
    if not dup_rate:
        return [(int(i), None) for i in order[:total]]

    n_dup = int(round(dup_rate * total))
    uniques = order[: total - n_dup]
    # static Zipf popularity over the unique set; prefix draws via cumsum
    weights = 1.0 / (rng.permutation(len(uniques)) + 1.0)
    cum = np.cumsum(weights)
    # how many re-asks land after each unique position (uniform over the stream)
    dups_after = np.bincount(rng.integers(1, len(uniques) + 1, size=n_dup),
                             minlength=len(uniques) + 1)
    stream: list[tuple[int, float | None]] = []
    for pos, idx in enumerate(uniques, 1):
        stream.append((int(idx), None))
        for _ in range(int(dups_after[pos])):
            # popularity-weighted draw among prompts already sent (indices < pos)
            u = rng.random() * cum[pos - 1]
            src = int(np.searchsorted(cum, u))
            stream.append((int(uniques[min(src, pos - 1)]), round(0.1 + 0.9 * rng.random(), 3)))
    return stream


def drive(config: GatewayConfig, prompts: list[str], indices: np.ndarray, *,
          model: str, seed: int, limit: int = 0, dup_rate: float = 0.0,
          log_every: int = 500) -> dict:
    """POST the seeded stream through an in-process gateway; return /stats."""
    rng = np.random.default_rng(seed)
    stream = build_stream(indices, rng, dup_rate, limit)
    n_dup = sum(1 for _, t in stream if t is not None)
    print(f"[drive] stream: {len(stream)} requests ({len(stream) - n_dup} unique + {n_dup} re-asks)")

    from fastapi.testclient import TestClient

    from gateway.app import create_app

    app = create_app(config)
    t0 = time.time()
    with TestClient(app) as client:  # lifespan: warms the embedder, saves the index on exit
        for i, (idx, temperature) in enumerate(stream, 1):
            body = {"model": model, "messages": [{"role": "user", "content": prompts[idx]}]}
            if temperature is not None:
                body["temperature"] = temperature
            r = client.post("/v1/chat/completions", json=body)
            r.raise_for_status()
            if i % log_every == 0 or i == len(stream):
                rate = i / (time.time() - t0)
                eta = (len(stream) - i) / rate if rate else 0
                print(f"[drive] {i}/{len(stream)}  {rate:.1f} req/s  eta {eta/60:.1f} min", flush=True)
        stats = client.get("/stats").json()
    return stats


def main() -> int:
    args = parse_args()

    if args.fresh:
        import redis

        redis.Redis.from_url(args.redis_url).flushdb()
        removed = []
        for p in (args.index_path, Path(str(args.index_path) + ".ids.json"), args.telemetry_out):
            if p.exists():
                p.unlink()
                removed.append(p.name)
        print(f"[fresh] flushed {args.redis_url}; removed {removed or 'nothing'}")

    prompts, trainval_idx, test_idx = load_prompt_split(
        args.data_dir, args.weak, args.strong, args.seed, args.test_frac
    )
    indices = {"trainval": trainval_idx, "test": test_idx,
               "all": np.concatenate([trainval_idx, test_idx])}[args.split]
    print(f"[drive] split={args.split} n={len(indices)} dup_rate={args.dup_rate}"
          + (f" (limited to {args.limit})" if args.limit else ""))

    stats = drive(make_config(args), prompts, indices,
                  model=args.model, seed=args.seed, limit=args.limit, dup_rate=args.dup_rate)

    hr = stats["hit_rate"]
    print(f"\n[done] requests={stats['requests']}  semantic_hit_rate={hr['semantic']:.4f}  "
          f"exact_hit_rate={hr['exact']:.4f}  cache_entries={stats['semantic_cache_entries']}")
    print(f"[done] cost=${stats['totals']['cost_usd']:.4f}  "
          f"saved=${stats['totals']['cost_saved_usd']:.4f}")
    print(f"[done] telemetry → {args.telemetry_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
