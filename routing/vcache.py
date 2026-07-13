"""vCache-style per-entry threshold calibration for the semantic cache (spec §2.3).

Offline math for Phase 3: given shadow-mode telemetry — per request, the top-1
cached neighbor, its cosine similarity, and whether serving that neighbor's
answer would have been *response-equivalent* to a fresh model call — learn a
per-entry admission threshold that maximizes hit rate subject to the error
bound ``P(incorrect hit) ≤ δ``.

The decision region per entry is one-sided, ``[t_e, 1]`` (admit iff sim ≥ t_e).
A region is *certified* iff the Clopper–Pearson one-sided upper confidence
bound (at ``conf``, default 95%) on its error rate is ≤ δ; among certified
candidates the smallest ``t_e`` is chosen (widest region ⇒ maximal hit rate).
With zero observed errors certification needs ``n ≥ log(1−conf)/log(1−δ)``
observations (≈59 for δ=0.05) — most entries never see that many neighbor
probes, hence a pooling hierarchy:

  entry level (n ≥ n_min and certifiable)
    → cluster level (faiss k-means neighborhoods, pooled observations)
      → conservative static fallback θ_safe

Resolution happens entirely offline: the artifact is a flat
``{entry_id: threshold}`` map, so the gateway's per-request work is one dict
lookup. Entries added online after calibration are absent from the map and get
the fallback — new embeddings start conservative, exactly vCache's semantics.
Cluster-level thresholds assume within-cluster exchangeability of the error
process (stated honestly in the write-up); entry-level certification needs no
such assumption.

Pure numpy + faiss; no torch, no scipy (the CP bound is a hand-rolled
bisection on the binomial CDF, mirroring the repo's hand-rolled AUC).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np


# -- Clopper–Pearson one-sided upper bound ---------------------------------


def _binom_cdf(k: int, n: int, p: float) -> float:
    """P(X ≤ k) for X ~ Binomial(n, p), summed in log space for stability."""
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    lp, lq = math.log(p), math.log1p(-p)
    log_terms: list[float] = []
    lc = 0.0  # log C(n, i), built incrementally
    for i in range(k + 1):
        if i > 0:
            lc += math.log(n - i + 1) - math.log(i)
        log_terms.append(lc + i * lp + (n - i) * lq)
    m = max(log_terms)
    return min(1.0, math.exp(m) * math.fsum(math.exp(t - m) for t in log_terms))


@lru_cache(maxsize=200_000)
def clopper_pearson_upper(k: int, n: int, conf: float = 0.95) -> float:
    """Smallest p with P(Binom(n, p) ≤ k) ≤ 1−conf — i.e. BetaInv(conf; k+1, n−k).

    The exact one-sided upper confidence bound on a binomial proportion after
    observing k errors in n trials. Bisection on the (monotone decreasing in p)
    binomial CDF; the k=0 case has the closed form 1 − (1−conf)^(1/n).
    """
    if n <= 0 or k >= n:
        return 1.0
    if k == 0:
        return 1.0 - (1.0 - conf) ** (1.0 / n)
    alpha = 1.0 - conf
    lo, hi = 0.0, 1.0  # invariant: cdf(lo) > alpha ≥ cdf(hi)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _binom_cdf(k, n, mid) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


# -- region certification ----------------------------------------------------


# Sentinel admission bound for "no certified region anywhere": cosine can never
# reach it, so unmapped entries are never served from the semantic cache.
FALLBACK_DISABLED = 2.0


def certify_threshold(
    sims: np.ndarray,
    correct: np.ndarray,
    delta: float,
    conf: float = 0.95,
    floor: float | None = None,
) -> float | None:
    """Smallest t whose region [t, 1] is certified at level δ, or None.

    Observations are (similarity, correctness) pairs for one entry (or one
    pooled neighborhood). Candidate thresholds are the observed similarity
    values; ties are kept together (a region boundary can only sit at a
    distinct value). Certification is non-monotone in t — widening the region
    with correct observations can *improve* the bound — so every candidate is
    checked and the smallest certified one wins. ``floor`` restricts candidates
    to t ≥ floor (used when certifying the global fallback region).
    """
    if len(sims) == 0:
        return None
    order = np.argsort(-np.asarray(sims, dtype=np.float64), kind="stable")
    s = np.asarray(sims, dtype=np.float64)[order]
    err = 1 - np.asarray(correct, dtype=int)[order]
    k_cum = np.cumsum(err)
    # A prefix is a valid region only where the sim value changes (or at the end).
    boundary = np.append(s[1:] != s[:-1], True)
    best: float | None = None
    for i in np.flatnonzero(boundary):
        if floor is not None and s[i] < floor:
            break  # s is descending — every further candidate is below the floor
        k_i, n_i = int(k_cum[i]), int(i) + 1
        if k_i > delta * n_i:  # CP upper bound always exceeds k/n — cheap skip
            continue
        if clopper_pearson_upper(k_i, n_i, conf) <= delta:
            best = float(s[i])  # keep scanning: deeper certified prefix ⇒ smaller t
    return best


# -- calibration hierarchy ---------------------------------------------------


@dataclass
class CalibrationResult:
    """Flat per-entry thresholds plus provenance and summary statistics."""

    thresholds: dict[str, float]
    source: dict[str, str]  # entry_id -> "entry" | "cluster" (fallback entries omitted)
    fallback: float
    delta: float
    conf: float
    stats: dict = field(default_factory=dict)

    def to_artifact(self) -> dict:
        return {
            "kind": "vcache-thresholds",
            "delta": self.delta,
            "conf": self.conf,
            "fallback": self.fallback,
            "stats": self.stats,
            "source": self.source,
            "entries": self.thresholds,
        }


def _auto_clusters(total_obs: int) -> int:
    """Enough clusters that each pools ~200 observations, clamped to [8, 512]."""
    return int(np.clip(total_obs // 200, 8, 512))


def calibrate(
    observations: dict[str, tuple[np.ndarray, np.ndarray]],
    entry_ids: Sequence[str],
    entry_vecs: np.ndarray | None,
    *,
    delta: float,
    conf: float = 0.95,
    n_min: int = 30,
    n_clusters: int = -1,
    fallback: float = 0.99,
    seed: int = 42,
) -> CalibrationResult:
    """Entry → (optional cluster) → certified-fallback threshold calibration.

    ``observations`` maps entry_id → (sims, correct) arrays from shadow
    telemetry. ``entry_ids``/``entry_vecs`` are the *full* cache index (aligned
    id list + (n, dim) float32 matrix) so cluster-level thresholds can cover
    entries that never received a neighbor probe themselves.

    ``n_clusters``: -1 disables neighborhood pooling (the default — measured
    on this project's held-out traffic, cluster-level regions certified
    in-sample but ran ~72% error out-of-sample: the within-cluster
    exchangeability assumption does not survive the train→test shift, so
    pooling is an explicit opt-in ablation); 0 picks k automatically from the
    observation count; >0 fixes k.

    ``fallback`` is a *floor*, not a promise: the served fallback is the
    smallest globally certified threshold ≥ ``fallback``. If even the global
    pool certifies no region — the honest outcome on traffic with no true
    redundancy — the fallback becomes ``FALLBACK_DISABLED`` and unmapped
    entries are never served semantically. A fixed θ_safe that the data
    contradicts would silently violate δ.
    """
    thresholds: dict[str, float] = {}
    source: dict[str, str] = {}
    total_obs = int(sum(len(s) for s, _ in observations.values()))

    # 1) entry level — needs enough of the entry's own history
    for eid, (s, y) in observations.items():
        if len(s) >= n_min:
            t = certify_threshold(s, y, delta, conf)
            if t is not None:
                thresholds[eid] = t
                source[eid] = "entry"

    # 2) cluster level (opt-in) — pool observations across k-means neighborhoods
    clusters_certified = 0
    n_clusters_used = 0
    if n_clusters >= 0 and entry_vecs is not None and len(entry_ids) > 0 and total_obs > 0:
        import faiss

        mat = np.ascontiguousarray(entry_vecs, dtype=np.float32)
        k = n_clusters or _auto_clusters(total_obs)
        k = max(1, min(k, len(entry_ids)))
        n_clusters_used = k
        km = faiss.Kmeans(mat.shape[1], k, seed=seed, niter=25, verbose=False)
        km.train(mat)
        _, assign = km.index.search(mat, 1)
        assign = assign.ravel()
        eid_to_cluster = {eid: int(c) for eid, c in zip(entry_ids, assign)}

        pooled_s: dict[int, list[np.ndarray]] = {}
        pooled_y: dict[int, list[np.ndarray]] = {}
        for eid, (s, y) in observations.items():
            c = eid_to_cluster.get(eid)
            if c is None:  # observation for an entry no longer in the index
                continue
            pooled_s.setdefault(c, []).append(np.asarray(s))
            pooled_y.setdefault(c, []).append(np.asarray(y))

        cluster_t: dict[int, float] = {}
        for c in pooled_s:
            t = certify_threshold(
                np.concatenate(pooled_s[c]), np.concatenate(pooled_y[c]), delta, conf
            )
            if t is not None:
                cluster_t[c] = t
        clusters_certified = len(cluster_t)

        for eid in entry_ids:
            if eid in thresholds:
                continue  # entry-level certification is more specific — keep it
            t = cluster_t.get(eid_to_cluster[eid])
            if t is not None:
                thresholds[eid] = t
                source[eid] = "cluster"

    # 3) certify the fallback itself on the global pool (floor = requested θ_safe)
    fallback_served = FALLBACK_DISABLED
    if observations:
        all_s = np.concatenate([s for s, _ in observations.values()])
        all_y = np.concatenate([y for _, y in observations.values()])
        t_fb = certify_threshold(all_s, all_y, delta, conf, floor=fallback)
        if t_fb is not None:
            fallback_served = t_fb

    n_total = len(entry_ids) if len(entry_ids) else len(observations)
    counts = {"entry": 0, "cluster": 0}
    for v in source.values():
        counts[v] += 1
    stats = {
        "entries_total": int(n_total),
        "entries_entry_level": counts["entry"],
        "entries_cluster_level": counts["cluster"],
        "entries_fallback": int(n_total - len(thresholds)),
        "clusters": n_clusters_used,
        "clusters_certified": clusters_certified,
        "observations": total_obs,
        "observed_entries": len(observations),
        "n_min": n_min,
        "seed": seed,
        "fallback_requested": fallback,
        "fallback_certified": fallback_served != FALLBACK_DISABLED,
    }
    return CalibrationResult(
        thresholds=thresholds, source=source, fallback=fallback_served,
        delta=delta, conf=conf, stats=stats,
    )


# -- telemetry parsing -------------------------------------------------------


def iter_shadow_rows(path: Path) -> Iterator[dict]:
    """Yield telemetry rows that carry a labeled shadow observation.

    Rows predating Phase 3 (or without a nearest neighbor / ground truth —
    empty index, replay-miss stubs, dangling payloads) are skipped.
    """
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if (
                row.get("sem_entry_id")
                and row.get("sim_score") is not None
                and row.get("sem_shadow_correct") is not None
            ):
                yield row


def parse_observations(path: Path) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict]:
    """Group shadow telemetry into per-entry (sims, correct) arrays + counters.

    The identity bucket (quantized sim = 1.0) is excluded: that region is
    governed by the gateway's verified-duplicate check (text equality — exact
    by construction), not by similarity thresholds. Cosine cannot distinguish
    a true re-ask from an embedding-truncation twin there, so those rows must
    not vote on threshold regions either way.
    """
    sims: dict[str, list[float]] = {}
    correct: dict[str, list[bool]] = {}
    total_lines = 0
    used = 0
    identity = 0
    with path.open(encoding="utf-8") as f:
        total_lines = sum(1 for line in f if line.strip())
    for row in iter_shadow_rows(path):
        # Same 6-dp quantization the gateway applies at serve time — thresholds
        # calibrated here and admissions there must share one similarity scale.
        sim = round(float(row["sim_score"]), 6)
        if sim >= 1.0:
            identity += 1
            continue
        eid = row["sem_entry_id"]
        sims.setdefault(eid, []).append(sim)
        correct.setdefault(eid, []).append(bool(row["sem_shadow_correct"]))
        used += 1
    obs = {
        eid: (np.asarray(sims[eid], dtype=np.float64), np.asarray(correct[eid], dtype=bool))
        for eid in sims
    }
    meta = {"rows_total": total_lines, "rows_used": used,
            "rows_identity_bucket": identity,
            "rows_skipped": total_lines - used - identity}
    return obs, meta
