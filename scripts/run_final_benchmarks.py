#!/usr/bin/env python
"""Phase 4 — end-to-end system benchmarks: ablation matrix + master Pareto plots.

Every configuration — driven and offline — is scored on the *identical* seeded
workload: the held-out test split streamed with 30% Zipf re-asks (the same
``build_stream(seed=42, dup_rate=0.3)`` the Phase 3 drives used), so numbers
are comparable across rows. Driven configs replay the stream through the real
gateway in-process; offline configs (baselines, α sweep, (α,τ) grid, oracle)
are evaluated on the stream's per-query outcomes with the Phase 0/2 machinery.

Metrics per request:
- cost     — telemetry ``cost_usd`` (escalations include the discarded weak
             call); offline = RouterBench recorded cost of the chosen path.
- quality  — RouterBench recorded quality of the *served* model on the
             stream's prompt; a semantic hit whose shadow label says the
             cached answer differs from a fresh call scores 0 (an answer to
             the wrong question earns nothing on these evals).
- latency  — the replay backend has no real model latency, so model time is
             SIMULATED from completion-token counts with the documented
             per-tier constants below (escalations serialize weak + strong);
             the measured in-process gateway time (embed + cache + verify) is
             added on top, and cache hits use pure measured latency. This is
             a modeling assumption, stated in the README, not a measurement.

Outputs:
  results/phase4_ablation.csv        one row per configuration
  results/phase4_pareto_cost.png     cost vs quality — the headline artifact
  results/phase4_pareto_latency.png  simulated p95/p99 vs quality
  results/phase4_summary.json        machine-readable numbers for the README

4 GB box: run unpiped, nothing else running (torch + the RouterBench frame).
  .venv/bin/python scripts/run_final_benchmarks.py
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

# Simulated serving-latency model (documented assumption; see module docstring).
# Representative public endpoint numbers for a 7B-class tier vs a frontier tier:
# time_ms = ttft_ms + completion_tokens / tok_per_s * 1000.
LATENCY_SIM = {
    "weak": {"ttft_ms": 150.0, "tok_per_s": 80.0},
    "strong": {"ttft_ms": 600.0, "tok_per_s": 30.0},
}

TOKENS_CACHE = "latency_tokens.npz"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--redis-url", default="redis://localhost:6379/2")
    ap.add_argument("--index", type=Path, default=ROOT / "data" / "semantic_cache_calib.faiss")
    ap.add_argument("--thresholds", type=Path, default=ROOT / "artifacts" / "cache_thresholds.json")
    ap.add_argument("--artifacts-dir", type=Path, default=ROOT / "artifacts")
    ap.add_argument("--model", default="gpt-4-1106-preview")
    ap.add_argument("--weak", default="mistral-7b")
    ap.add_argument("--strong", default="gpt-4")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--dup-rate", type=float, default=0.30)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--theta-static", type=float, default=0.90,
                    help="static-θ counterfactual row (Phase 1 baseline)")
    ap.add_argument("--grid-n", type=int, default=25, help="α/τ quantile grid size")
    ap.add_argument("--force-drive", action="store_true")
    ap.add_argument("--cache-telemetry", type=Path,
                    default=ROOT / "results" / "telemetry_eval.jsonl",
                    help="cache-only drive to reuse (Phase 3 eval, same stream)")
    ap.add_argument("--out-csv", type=Path, default=ROOT / "results" / "phase4_ablation.csv")
    ap.add_argument("--out-cost-plot", type=Path, default=ROOT / "results" / "phase4_pareto_cost.png")
    ap.add_argument("--out-latency-plot", type=Path,
                    default=ROOT / "results" / "phase4_pareto_latency.png")
    ap.add_argument("--out-summary", type=Path, default=ROOT / "results" / "phase4_summary.json")
    return ap.parse_args(argv)


def sim_ms(tier: str, tokens: np.ndarray | float) -> np.ndarray | float:
    p = LATENCY_SIM[tier]
    return p["ttft_ms"] + np.asarray(tokens, dtype=float) / p["tok_per_s"] * 1000.0


# -- corpus: dataset + completion-token estimates + weak-answer texts ----------


def _extract_answers(df, models: dict, weak: str, strong: str, expected_n: int):
    """Weak+strong answer texts per kept row, filtered exactly like build_dataset."""
    import pandas as pd

    from gateway.backends import _unwrap_response

    qcol_w, ccol_w = models[weak]
    qcol_s, ccol_s = models[strong]
    pair = df[[qcol_w, ccol_w, qcol_s, ccol_s]].apply(pd.to_numeric, errors="coerce")
    sub = df.loc[pair.notna().all(axis=1)]
    if len(sub) != expected_n:
        raise RuntimeError(f"answer rows ({len(sub)}) != dataset rows ({expected_n}) — filter drift")
    weak_texts = [_unwrap_response(r) for r in sub[f"{weak}|model_response"].tolist()]
    strong_texts = [_unwrap_response(r) for r in sub[f"{strong}|model_response"].tolist()]
    return weak_texts, strong_texts


def load_corpus(args: argparse.Namespace):
    """RoutingDataset + per-query completion-token estimates (cached) + weak texts.

    The ~1 GB raw frame is freed before anything heavy runs (4 GB box).
    Weak-answer texts are returned because the verifier's embedding cache is
    keyed by their content hash (routing.embeddings.embed_corpus).
    """
    from gateway.backends import estimate_tokens
    from routing.data import build_dataset, discover_schema, ensure_dataset, load_frame, select_pair

    df = load_frame(ensure_dataset(args.data_dir))
    models = discover_schema(df)
    weak_name, strong_name = select_pair(df, models, args.weak, args.strong)
    ds = build_dataset(df, models, weak_name, strong_name)
    weak_texts, strong_texts = _extract_answers(df, models, weak_name, strong_name, ds.n)
    del df

    cache = args.data_dir / TOKENS_CACHE
    if cache.exists():
        z = np.load(cache)
        if len(z["weak_tokens"]) == ds.n:
            return ds, z["weak_tokens"], z["strong_tokens"], weak_texts
        print(f"[tokens] {cache.name} row-count mismatch — recomputing")
    weak_tokens = np.array([estimate_tokens(t) for t in weak_texts], dtype=np.int32)
    strong_tokens = np.array([estimate_tokens(t) for t in strong_texts], dtype=np.int32)
    np.savez(cache, weak_tokens=weak_tokens, strong_tokens=strong_tokens)
    print(f"[tokens] cached completion-token estimates → {cache}")
    return ds, weak_tokens, strong_tokens, weak_texts


# -- drives ---------------------------------------------------------------------


def drive_config(name: str, telemetry: Path, overrides: dict, args, prompts, test_idx) -> None:
    """One in-process gateway drive of the shared stream under ``overrides``."""
    from drive_cache_workload import drive
    from eval_cache import _clear_exact_namespace

    from gateway.config import GatewayConfig

    if telemetry.exists():
        telemetry.unlink()
    base = dict(
        redis_url=args.redis_url, backend="replay", data_dir=str(args.data_dir),
        telemetry_path=str(telemetry), artifacts_dir=str(args.artifacts_dir),
        vcache_thresholds_path=str(args.thresholds),
    )
    scratch = None
    if overrides.get("cache_enabled", True):
        cleared = _clear_exact_namespace(args.redis_url)
        print(f"[{name}] cleared {cleared} exact-cache keys")
        scratch = tempfile.TemporaryDirectory(prefix=f"final_{name}_")
        tmp_index = Path(scratch.name) / "sem.faiss"
        shutil.copy2(args.index, tmp_index)
        shutil.copy2(Path(str(args.index) + ".ids.json"), Path(str(tmp_index) + ".ids.json"))
        base["semantic_index_path"] = str(tmp_index)
    else:
        base["semantic_index_path"] = ""  # no cache, no persistence

    cfg = GatewayConfig(**base, **overrides)
    print(f"[{name}] driving test split (dup_rate={args.dup_rate}) → {telemetry}", flush=True)
    try:
        drive(cfg, prompts, test_idx, model=args.model, seed=args.seed,
              limit=args.limit, dup_rate=args.dup_rate)
    finally:
        if scratch is not None:
            scratch.cleanup()


# -- scoring ---------------------------------------------------------------------


@dataclass(frozen=True)
class ConfigPoint:
    """One row of the ablation matrix; also a point on the frontier plots."""

    name: str
    kind: str  # "driven" | "offline" | "counterfactual"
    n: int
    cost_per_query: float
    mean_quality: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    strong_fraction: float  # of backend-served requests, fraction served strong
    cache_hit_rate: float
    cache_error_rate: float  # P(incorrect | semantic hit)
    escalation_rate: float  # escalations / requests
    cost_saved_usd: float
    stub_rows: int = 0


def _percentiles(lat: np.ndarray) -> tuple[float, float, float]:
    p = np.percentile(lat, [50, 95, 99])
    return float(p[0]), float(p[1]), float(p[2])


def load_rows(telemetry: Path) -> list[dict]:
    rows = [json.loads(l) for l in telemetry.read_text().splitlines()]
    return [r for r in rows if r.get("status_code") == 200]


def score_driven(name: str, telemetry: Path, stream, ds, weak_tokens) -> ConfigPoint:
    """Join telemetry rows (file order) to the seeded stream (same order)."""
    rows = load_rows(telemetry)
    if len(rows) != len(stream):
        raise RuntimeError(f"[{name}] {len(rows)} telemetry rows != {len(stream)} stream "
                           f"requests — was the drive interrupted or the file appended twice?")
    col = {m: i for i, m in enumerate(ds.model_names)}
    cost = quality = saved = 0.0
    lat = np.empty(len(rows))
    hits_sem = hits_exact = errors = escal = served = served_strong = stubs = 0
    for i, (row, (pidx, _temp)) in enumerate(zip(rows, stream)):
        layer = row.get("cache_layer")
        served_model = row.get("model_served")
        q_served = float(ds.quality[pidx, col[served_model]]) if served_model in col else 0.0
        saved += float(row.get("cost_saved_usd") or 0.0)
        if layer is not None:
            lat[i] = row["total_ms"]  # measured — a hit does no model work
            if layer == "exact":
                hits_exact += 1
                quality += q_served
            else:
                hits_sem += 1
                correct = row.get("sem_shadow_correct")
                errors += correct is False
                quality += 0.0 if correct is False else q_served
            continue
        served += 1
        cost += float(row["cost_usd"])
        quality += q_served
        stubs += row.get("replay_hit") is False
        tier = "strong" if served_model == ds.strong_name else "weak"
        served_strong += tier == "strong"
        t = row["total_ms"] + sim_ms(tier, row["completion_tokens"])
        if row.get("escalated"):
            escal += 1
            t += sim_ms("weak", int(weak_tokens[pidx]))  # discarded weak stage, serial
        lat[i] = t
    n = len(rows)
    p50, p95, p99 = _percentiles(lat)
    return ConfigPoint(
        name=name, kind="driven", n=n, cost_per_query=cost / n, mean_quality=quality / n,
        p50_ms=p50, p95_ms=p95, p99_ms=p99,
        strong_fraction=served_strong / served if served else 0.0,
        cache_hit_rate=(hits_sem + hits_exact) / n,
        cache_error_rate=errors / hits_sem if hits_sem else 0.0,
        escalation_rate=escal / n, cost_saved_usd=saved, stub_rows=stubs,
    )


def score_static_counterfactual(name: str, telemetry: Path, stream, ds, theta: float) -> ConfigPoint:
    """Phase 1 static-θ cache scored on the shadow-labeled cache-only drive.

    Phase 1 admission (sim ≥ θ, identity bucket included, no verified ramp)
    replayed over the recorded observations — eval_cache.score_policy's static
    semantics, here with quality attached: a shadow-incorrect hit scores 0.
    Caveat (as in Phase 3): counterfactual from one pass, cache contents are
    policy-dependent; hit latency uses the median measured hit latency.
    """
    rows = load_rows(telemetry)
    if len(rows) != len(stream):
        raise RuntimeError(f"[{name}] row/stream length mismatch")
    col = {m: i for i, m in enumerate(ds.model_names)}
    hit_lat = [r["total_ms"] for r in rows if r.get("cache_layer")]
    hit_ms = float(np.median(hit_lat)) if hit_lat else 1.0
    cost = quality = saved = 0.0
    lat = np.empty(len(rows))
    hits = errors = 0
    for i, (row, (pidx, _)) in enumerate(zip(rows, stream)):
        sim = row.get("sim_score")
        served_model = row.get("model_served")
        q_served = float(ds.quality[pidx, col[served_model]]) if served_model in col else 0.0
        if row.get("cache_layer") == "exact":  # exact hit under any semantic policy
            quality += q_served
            lat[i] = row["total_ms"]
        elif sim is not None and round(float(sim), 6) >= theta:
            hits += 1
            correct = row.get("sem_shadow_correct")
            errors += correct is False
            quality += 0.0 if correct is False else q_served
            # avoided fresh-call cost: what this request actually paid (miss)
            # or actually saved (it was an adaptive hit already)
            saved += float(row["cost_usd"] or 0.0) + float(row.get("cost_saved_usd") or 0.0)
            lat[i] = hit_ms
        else:
            cost += float(row["cost_usd"])
            quality += q_served
            lat[i] = row["total_ms"] + sim_ms(
                "strong" if served_model == ds.strong_name else "weak",
                row["completion_tokens"])
    n = len(rows)
    p50, p95, p99 = _percentiles(lat)
    return ConfigPoint(
        name=name, kind="counterfactual", n=n, cost_per_query=cost / n,
        mean_quality=quality / n, p50_ms=p50, p95_ms=p95, p99_ms=p99,
        strong_fraction=1.0, cache_hit_rate=hits / n,
        cache_error_rate=errors / hits if hits else 0.0,
        escalation_rate=0.0, cost_saved_usd=saved,
    )


def score_offline(name: str, kind: str, seq: np.ndarray, ds, weak_tokens, strong_tokens,
                  routed_strong: np.ndarray, escalated: np.ndarray | None = None) -> ConfigPoint:
    """Offline policy on the stream: masks are per stream-request (len(seq))."""
    wq, sq = ds.weak_quality[seq], ds.strong_quality[seq]
    wc, sc = ds.weak_cost[seq], ds.strong_cost[seq]
    wt, st = weak_tokens[seq], strong_tokens[seq]
    if escalated is None:
        escalated = np.zeros(len(seq), dtype=bool)
    served_strong = routed_strong | escalated
    cost = np.where(routed_strong, sc, wc) + np.where(escalated, sc, 0.0)
    quality = np.where(served_strong, sq, wq)
    lat = np.where(routed_strong, sim_ms("strong", st), sim_ms("weak", wt)) \
        + np.where(escalated, sim_ms("strong", st), 0.0)
    p50, p95, p99 = _percentiles(lat)
    return ConfigPoint(
        name=name, kind=kind, n=len(seq), cost_per_query=float(cost.mean()),
        mean_quality=float(quality.mean()), p50_ms=p50, p95_ms=p95, p99_ms=p99,
        strong_fraction=float(served_strong.mean()), cache_hit_rate=0.0,
        cache_error_rate=0.0, escalation_rate=float(escalated.mean()),
        cost_saved_usd=0.0,
    )


def grid_axes(values: np.ndarray, n: int) -> np.ndarray:
    """Quantile-spaced thresholds + endpoints (as scripts/train_verifier.py)."""
    qs = np.quantile(values, np.linspace(0.0, 1.0, n))
    return np.unique(np.round(np.concatenate([[0.0, 1.0], qs]), 6))


def front_of(points: list[ConfigPoint], xattr: str = "cost_per_query") -> list[ConfigPoint]:
    """Non-dominated set: minimal x, maximal quality."""
    pts = sorted(points, key=lambda p: (getattr(p, xattr), -p.mean_quality))
    front: list[ConfigPoint] = []
    best_q = -np.inf
    for p in pts:
        if p.mean_quality > best_q:
            front.append(p)
            best_q = p.mean_quality
    return front


# -- plots ------------------------------------------------------------------------


def _style_axis(ax, xlabel: str, ylabel: str) -> None:
    from routing.plotting import GRID as GRIDC
    from routing.plotting import LABEL, SPINE

    ax.set_xlabel(xlabel, color=LABEL)
    ax.set_ylabel(ylabel, color=LABEL)
    ax.grid(True, color=GRIDC, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(SPINE)
    ax.tick_params(colors=LABEL)


def _draw_families(ax, x_of, families, anchors, driven) -> None:
    """One frontier panel: swept families as lines, anchors and driven points as marks."""
    from routing.plotting import BLUE, GRAY, GREEN, INK, SURFACE, VIOLET, YELLOW

    random_pts, router_pts, cascade_front = families
    rp = sorted(random_pts, key=x_of)
    ax.plot([x_of(p) for p in rp], [p.mean_quality for p in rp], linestyle="--",
            linewidth=2, color=GRAY, marker="o", markersize=3.5,
            label="random mix (p strong swept)", zorder=2)
    tp = sorted(router_pts, key=x_of)
    ax.plot([x_of(p) for p in tp], [p.mean_quality for p in tp], linestyle="-",
            linewidth=2, color=BLUE, marker="o", markersize=4.5,
            markeredgecolor=SURFACE, markeredgewidth=1.0,
            label="learned router (α swept)", zorder=3)
    cp = sorted(cascade_front, key=x_of)
    ax.plot([x_of(p) for p in cp], [p.mean_quality for p in cp], linestyle="-",
            linewidth=2, color=VIOLET, marker="o", markersize=4.5,
            markeredgecolor=SURFACE, markeredgewidth=1.0,
            label="router + cascade, (α, τ) front", zorder=3)

    weak_pt, strong_pt, oracle_pt = anchors
    for p, color, dy in ((weak_pt, YELLOW, -14), (strong_pt, GREEN, 8)):
        ax.scatter(x_of(p), p.mean_quality, marker="D", s=90, color=color,
                   edgecolor=SURFACE, linewidth=1.2, zorder=5)
        ax.annotate(p.name, (x_of(p), p.mean_quality), textcoords="offset points",
                    xytext=(8, dy), fontsize=8.5, color=color)
    ax.scatter(x_of(oracle_pt), oracle_pt.mean_quality, marker="*", s=220,
               color=VIOLET, edgecolor=SURFACE, linewidth=1.0, zorder=5)
    ax.annotate("oracle (pair) — upper bound", (x_of(oracle_pt), oracle_pt.mean_quality),
                textcoords="offset points", xytext=(8, 6), fontsize=8.5, color=VIOLET)

    markers = {"cache only": "v", "router only": "s", "router + cascade": "^",
               "full system": "*"}
    # per-point placement: full system and router+cascade share a quality value,
    # and cache only sits beside always-strong — default offsets collide.
    label_pos = {"cache only": (-10, 8, "right"), "router only": (8, -12, "left"),
                 "router + cascade": (-12, 10, "right"), "full system": (-10, -16, "right")}
    for p in driven:
        m = markers.get(p.name, "o")
        dx, dy, ha = label_pos.get(p.name, (8, -12, "left"))
        ax.scatter(x_of(p), p.mean_quality, marker=m, s=260 if m == "*" else 110,
                   color=INK, edgecolor=SURFACE, linewidth=1.2, zorder=6)
        ax.annotate(f"{p.name} (driven)", (x_of(p), p.mean_quality),
                    textcoords="offset points", xytext=(dx, dy), fontsize=8.5,
                    color=INK, ha=ha)


def plot_cost(families, anchors, driven, out_path: Path) -> None:
    from routing.plotting import INK, SURFACE
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    _draw_families(ax, lambda p: p.cost_per_query, families, anchors, driven)
    _style_axis(ax, "cost per query (USD) — 30% re-ask workload",
                "mean quality (RouterBench score)")
    ax.set_title("Phase 4 — system cost/quality frontier on the held-out workload",
                 color=INK, fontsize=12)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def plot_latency(families, anchors, driven, out_path: Path) -> None:
    from routing.plotting import INK, LABEL, SURFACE
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), sharey=True)
    fig.patch.set_facecolor(SURFACE)
    for ax, attr, tail in ((axes[0], "p95_ms", "p95"), (axes[1], "p99_ms", "p99")):
        ax.set_facecolor(SURFACE)
        random_pts, router_pts, cascade_pts = families
        fams = (random_pts, router_pts, front_of(cascade_pts, attr))
        _draw_families(ax, lambda p, a=attr: getattr(p, a) / 1000.0, fams, anchors, driven)
        _style_axis(ax, f"{tail} latency (s) — simulated model time + measured gateway time",
                    "mean quality (RouterBench score)" if attr == "p95_ms" else "")
        ax.set_title(f"{tail} tail latency vs quality", color=INK, fontsize=11)
        if attr == "p95_ms":
            ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    fig.suptitle("Phase 4 — tail latency vs quality (latency model: "
                 f"weak {LATENCY_SIM['weak']['ttft_ms']:.0f}ms TTFT + {LATENCY_SIM['weak']['tok_per_s']:.0f} tok/s, "
                 f"strong {LATENCY_SIM['strong']['ttft_ms']:.0f}ms TTFT + {LATENCY_SIM['strong']['tok_per_s']:.0f} tok/s)",
                 color=LABEL, fontsize=10, y=1.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


# -- main --------------------------------------------------------------------------


def main() -> int:
    args = parse_args()
    from drive_cache_workload import build_stream
    from routing.embeddings import embed_corpus, stratified_split
    from routing.learned import MFParams, load_json_config
    from routing.verifier import VerifierParams

    ds, weak_tokens, strong_tokens, weak_texts = load_corpus(args)
    _, test_idx = stratified_split(ds.eval_names, test_frac=args.test_frac, seed=args.seed)
    stream = build_stream(test_idx, np.random.default_rng(args.seed), args.dup_rate, args.limit)
    seq = np.array([i for i, _ in stream])
    print(f"[stream] {len(stream)} requests over {len(test_idx)} test prompts "
          f"(dup_rate={args.dup_rate}, seed={args.seed})")

    joint = load_json_config(args.artifacts_dir / "verifier")
    alpha_joint = float(joint["alpha_cascade_default"])
    tau_joint = float(joint["tau_default"])

    # -- drives (sequential; each loads its own gateway in-process) --------------
    drives = {
        "router only": (ROOT / "results" / "telemetry_router_only.jsonl", dict(
            cache_enabled=False, vcache_enabled=False, router_enabled=True,
            cascade_enabled=False, router_alpha=alpha_joint)),
        "router + cascade": (ROOT / "results" / "telemetry_cascade.jsonl", dict(
            cache_enabled=False, vcache_enabled=False, router_enabled=True,
            cascade_enabled=True, router_alpha=alpha_joint)),
        "full system": (ROOT / "results" / "telemetry_full.jsonl", dict(
            cache_enabled=True, vcache_enabled=True, router_enabled=True,
            cascade_enabled=True, router_alpha=alpha_joint, semcache_shadow=True)),
    }
    for name, (telemetry, overrides) in drives.items():
        if telemetry.exists() and not args.force_drive:
            print(f"[{name}] reusing {telemetry}")
            continue
        drive_config(name.replace(" ", "_").replace("+", ""), telemetry, overrides,
                     args, ds.prompts, test_idx)

    if not args.cache_telemetry.exists():
        raise SystemExit(f"[error] cache-only telemetry missing: {args.cache_telemetry} "
                         "— run scripts/eval_cache.py (or scripts/sweep_redundancy.py) first")

    # -- driven + counterfactual rows --------------------------------------------
    driven = [score_driven("cache only", args.cache_telemetry, stream, ds, weak_tokens)]
    for name, (telemetry, _o) in drives.items():
        driven.append(score_driven(name, telemetry, stream, ds, weak_tokens))
    static_row = score_static_counterfactual(
        f"static θ={args.theta_static:g} cache", args.cache_telemetry, stream, ds,
        args.theta_static)

    # -- offline families on the same stream --------------------------------------
    v_prompts = embed_corpus(ds.prompts, tag="prompts")
    v_answers = embed_corpus(weak_texts, tag="weak_answers")
    probs = MFParams.load(args.artifacts_dir / "router").predict(v_prompts)[seq]
    vscores = VerifierParams.load(args.artifacts_dir / "verifier").score(
        v_prompts[seq], v_answers[seq])
    del v_prompts, v_answers

    zeros = np.zeros(len(seq), dtype=bool)
    ones = np.ones(len(seq), dtype=bool)
    always_weak = score_offline("always-weak", "offline", seq, ds, weak_tokens, strong_tokens, zeros)
    always_strong = score_offline("always-strong", "offline", seq, ds, weak_tokens, strong_tokens, ones)
    oracle = score_offline("oracle (pair)", "offline", seq, ds, weak_tokens, strong_tokens,
                           (ds.strong_quality > ds.weak_quality)[seq])

    rand = np.random.default_rng(args.seed).random(len(seq))
    random_pts = [score_offline(f"random p={p:.2f}", "offline", seq, ds, weak_tokens,
                                strong_tokens, rand < p) for p in np.linspace(0.0, 1.0, 21)]
    router_pts = [score_offline(f"router α={a:g}", "offline", seq, ds, weak_tokens,
                                strong_tokens, probs >= a) for a in grid_axes(probs, args.grid_n)]
    cascade_pts = []
    for a in grid_axes(probs, args.grid_n):
        routed = probs >= a
        for t in grid_axes(vscores, args.grid_n):
            cascade_pts.append(score_offline(
                f"cascade α={a:g} τ={t:g}", "offline", seq, ds, weak_tokens, strong_tokens,
                routed, ~routed & (vscores < t)))
    cascade_front = front_of(cascade_pts)

    # matched-traffic random reference: same strong share as the full system
    full_row = next(p for p in driven if p.name == "full system")
    p_match = full_row.strong_fraction
    random_matched = score_offline(f"random (p={p_match:.2f}, traffic-matched)", "offline",
                                   seq, ds, weak_tokens, strong_tokens, rand < p_match)

    # -- consistency checks ---------------------------------------------------------
    offline_router_pt = score_offline("check", "offline", seq, ds, weak_tokens, strong_tokens,
                                      probs >= alpha_joint)
    driven_router_pt = next(p for p in driven if p.name == "router only")
    dq = abs(driven_router_pt.mean_quality - offline_router_pt.mean_quality)
    dc = abs(driven_router_pt.cost_per_query - offline_router_pt.cost_per_query)
    rel_c = dc / offline_router_pt.cost_per_query
    check_router = dq < 0.005 and rel_c < 0.02
    print(f"\n[check] driven router-only vs offline α={alpha_joint:.4f}: "
          f"Δquality={dq:.5f}, Δcost={rel_c:.3%} → {'PASS' if check_router else 'FAIL'}")
    check_delta = full_row.cache_error_rate == 0.0
    print(f"[check] full-system semantic error rate = {full_row.cache_error_rate:.4f} "
          f"(δ=0.05 bound) → {'PASS' if check_delta else 'WITHIN δ' if full_row.cache_error_rate <= 0.05 else 'FAIL'}")

    # -- ablation matrix ---------------------------------------------------------------
    matrix = [always_weak, random_matched, always_strong, static_row, *driven, oracle]
    q_strong = always_strong.mean_quality
    c_strong = always_strong.cost_per_query
    print(f"\n{'config':<28} {'$/query':>10} {'Δcost':>7} {'quality':>8} {'%strong-q':>9} "
          f"{'p50':>7} {'p95':>7} {'p99':>8} {'strong%':>8} {'hit%':>6} {'err|hit':>8} {'esc%':>6}")
    for p in matrix:
        print(f"{p.name:<28} {p.cost_per_query:>10.6f} {p.cost_per_query / c_strong:>7.1%} "
              f"{p.mean_quality:>8.4f} {p.mean_quality / q_strong:>9.1%} "
              f"{p.p50_ms / 1000:>6.2f}s {p.p95_ms / 1000:>6.2f}s {p.p99_ms / 1000:>7.2f}s "
              f"{p.strong_fraction:>8.1%} {p.cache_hit_rate:>6.1%} "
              f"{p.cache_error_rate:>8.4f} {p.escalation_rate:>6.1%}")

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(list(asdict(matrix[0]).keys()))
        for p in matrix:
            w.writerow(list(asdict(p).values()))
    print(f"\n[csv] {args.out_csv}")

    summary = {
        "latency_sim": LATENCY_SIM,
        "stream": {"n": len(stream), "dup_rate": args.dup_rate, "seed": args.seed,
                   "test_prompts": len(test_idx)},
        "operating_point": {"alpha": alpha_joint, "tau": tau_joint, "delta": 0.05},
        "checks": {"router_only_matches_offline": check_router,
                   "full_system_zero_cache_errors": check_delta},
        "matrix": [asdict(p) for p in matrix],
    }
    args.out_summary.write_text(json.dumps(summary, indent=2))
    print(f"[json] {args.out_summary}")

    families = (random_pts, router_pts, cascade_front)
    anchors = (always_weak, always_strong, oracle)
    plot_cost(families, anchors, driven, args.out_cost_plot)
    print(f"[plot] {args.out_cost_plot}")
    plot_latency((random_pts, router_pts, cascade_pts), anchors, driven, args.out_latency_plot)
    print(f"[plot] {args.out_latency_plot}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
