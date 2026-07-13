"""Phase 3 math: Clopper–Pearson bound, region certification, calibration hierarchy."""

from __future__ import annotations

import numpy as np
import pytest

from routing.vcache import (
    FALLBACK_DISABLED,
    calibrate,
    certify_threshold,
    clopper_pearson_upper,
    parse_observations,
)


# -- Clopper–Pearson upper bound ---------------------------------------------


def test_cp_zero_errors_matches_closed_form():
    # k=0 ⇒ upper = 1 − (1−conf)^(1/n)
    for n in (10, 59, 200):
        assert clopper_pearson_upper(0, n, 0.95) == pytest.approx(1 - 0.05 ** (1 / n), abs=1e-9)


def test_cp_bisection_consistent_with_closed_form_shape():
    # ~59 clean observations are needed to certify δ=0.05 at 95% (rule-of-three analogue)
    assert clopper_pearson_upper(0, 58) > 0.05
    assert clopper_pearson_upper(0, 59) <= 0.05


def test_cp_monotonicity():
    assert clopper_pearson_upper(0, 100) < clopper_pearson_upper(0, 50)  # more data ⇒ tighter
    assert clopper_pearson_upper(2, 100) > clopper_pearson_upper(1, 100)  # more errors ⇒ looser
    assert clopper_pearson_upper(1, 100) > 1 / 100  # always exceeds the MLE


def test_cp_edge_cases():
    assert clopper_pearson_upper(0, 0) == 1.0
    assert clopper_pearson_upper(5, 5) == 1.0


# -- region certification ------------------------------------------------------


def test_certify_all_correct_takes_the_widest_region():
    sims = np.linspace(0.80, 0.99, 100)
    correct = np.ones(100, dtype=bool)
    t = certify_threshold(sims, correct, delta=0.05)
    assert t == pytest.approx(0.80)  # n=100, k=0 certifies; smallest t wins


def test_certify_returns_none_when_data_is_too_sparse():
    sims = np.linspace(0.9, 0.99, 10)
    correct = np.ones(10, dtype=bool)
    assert certify_threshold(sims, correct, delta=0.05) is None  # CP(0,10)≈0.26 > δ


def test_certify_stops_at_the_error_band():
    # 100 correct observations in [0.90, 0.99], 40 errors in [0.70, 0.84].
    # The region may absorb exactly one error: at t=0.84, k=1/n=101 gives
    # CP ≈ 0.047 ≤ δ; one error deeper (k=2, n=102) blows the bound.
    sims = np.concatenate([np.linspace(0.90, 0.99, 100), np.linspace(0.70, 0.84, 40)])
    correct = np.concatenate([np.ones(100, dtype=bool), np.zeros(40, dtype=bool)])
    t = certify_threshold(sims, correct, delta=0.05)
    assert t == pytest.approx(0.84)
    assert clopper_pearson_upper(1, 101) <= 0.05 < clopper_pearson_upper(2, 102)


def test_certify_keeps_tied_sims_together():
    # 70 correct at sim 0.95, one error also exactly at 0.95: the region ending
    # at 0.95 must include the error (k=1, n=71 — still certifiable at δ=0.05
    # only if CP allows; check the boundary handling doesn't split the tie).
    sims = np.array([0.95] * 71 + [0.99] * 10)
    correct = np.array([True] * 70 + [False] + [True] * 10)
    t = certify_threshold(sims, correct, delta=0.05)
    if t is not None and t == pytest.approx(0.95):
        assert clopper_pearson_upper(1, 81) <= 0.05


def test_certify_empty():
    assert certify_threshold(np.array([]), np.array([]), delta=0.05) is None


# -- calibration hierarchy ------------------------------------------------------


def _cluster_vecs(center: np.ndarray, n: int, rng) -> np.ndarray:
    vecs = center + 0.01 * rng.standard_normal((n, len(center))).astype(np.float32)
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


def test_calibrate_hierarchy_entry_cluster_fallback():
    rng = np.random.default_rng(0)
    d = 8
    # two well-separated neighborhoods on the unit sphere
    c1 = np.eye(d, dtype=np.float32)[0]
    c2 = np.eye(d, dtype=np.float32)[1]
    ids_a = [f"a{i}" for i in range(20)]  # cluster A: sparse per-entry, clean pooled
    ids_b = [f"b{i}" for i in range(20)]  # cluster B: error-laden ⇒ fallback
    # "rich" sits in cluster A with enough history of its own; "cold" sits in
    # cluster A with no history at all.
    entry_ids = ids_a + ids_b + ["rich", "cold"]
    vecs = np.concatenate([
        _cluster_vecs(c1, 20, rng), _cluster_vecs(c2, 20, rng),
        _cluster_vecs(c1, 1, rng), _cluster_vecs(c1, 1, rng),
    ])

    obs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    # "rich": enough clean history of its own → entry-level threshold at its min sim
    obs["rich"] = (np.linspace(0.88, 0.99, 80), np.ones(80, dtype=bool))
    # each A entry: 10 clean observations — sparse alone, 200 pooled ⇒ cluster level
    for eid in ids_a:
        obs[eid] = (np.linspace(0.90, 0.98, 10), np.ones(10, dtype=bool))
    # each B entry: half errors ⇒ nothing certifiable even pooled
    for eid in ids_b:
        obs[eid] = (np.linspace(0.90, 0.98, 10),
                    np.array([True, False] * 5, dtype=bool))

    result = calibrate(obs, entry_ids, vecs, delta=0.05, n_min=30,
                       n_clusters=2, fallback=0.99, seed=0)

    assert result.source["rich"] == "entry"
    assert result.thresholds["rich"] == pytest.approx(0.88)
    # Cluster pooling includes certified members' histories (within-cluster
    # exchangeability): cluster A's pooled min sim is rich's 0.88.
    for eid in ids_a:
        assert result.source[eid] == "cluster"
        assert result.thresholds[eid] == pytest.approx(0.88)
    for eid in ids_b:
        assert eid not in result.thresholds  # fallback: omitted from the map
    # "cold" (no observations) inherits its neighborhood's certified threshold
    assert result.source.get("cold") == "cluster"
    assert result.thresholds["cold"] == pytest.approx(0.88)
    assert result.stats["entries_fallback"] == len(ids_b)


def test_calibrate_without_vectors_is_entry_level_only():
    obs = {"e1": (np.linspace(0.9, 0.99, 80), np.ones(80, dtype=bool))}
    result = calibrate(obs, ["e1"], None, delta=0.05, n_min=30, fallback=0.99)
    assert result.source == {"e1": "entry"}
    assert result.stats["entries_cluster_level"] == 0


def test_fallback_is_certified_on_the_global_pool():
    # 200 clean observations at sim ≥ 0.992: the global region [0.992, 1]
    # certifies, so the served fallback is the certified boundary (≥ the floor).
    obs = {f"e{i}": (np.linspace(0.992, 0.999, 20), np.ones(20, dtype=bool))
           for i in range(10)}
    result = calibrate(obs, list(obs), None, delta=0.05, n_min=30, fallback=0.99)
    assert result.stats["fallback_certified"] is True
    assert result.fallback == pytest.approx(0.992)


def test_uncertifiable_fallback_disables_semantic_admission():
    # Errors dominate everywhere (the natural-RouterBench outcome): a fixed
    # θ_safe would violate δ, so the fallback must disable unmapped entries.
    obs = {f"e{i}": (np.linspace(0.99, 1.0, 20),
                     np.array([True] + [False] * 19))
           for i in range(10)}
    result = calibrate(obs, list(obs), None, delta=0.05, n_min=30, fallback=0.99)
    assert result.stats["fallback_certified"] is False
    assert result.fallback == FALLBACK_DISABLED
    assert not result.thresholds


def test_certify_floor_restricts_candidates():
    sims = np.linspace(0.90, 0.99, 200)
    correct = np.ones(200, dtype=bool)
    assert certify_threshold(sims, correct, delta=0.05) == pytest.approx(0.90)
    t = certify_threshold(sims, correct, delta=0.05, floor=0.95)
    assert t is not None and t >= 0.95


# -- workload stream ------------------------------------------------------------


def test_build_stream_dup_semantics():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from drive_cache_workload import build_stream

    indices = np.arange(100, 300)
    rng = np.random.default_rng(7)
    stream = build_stream(indices, rng, dup_rate=0.3)
    assert len(stream) == len(indices)  # total budget unchanged
    dups = [(i, t) for i, t in stream if t is not None]
    assert len(dups) == round(0.3 * len(indices))
    assert all(0.1 <= t <= 1.0 for _, t in dups)
    # every re-ask targets a prompt already sent fresh earlier in the stream
    seen: set[int] = set()
    for idx, temp in stream:
        if temp is None:
            seen.add(idx)
        else:
            assert idx in seen
    # dup_rate=0 keeps the plain unique permutation
    plain = build_stream(indices, np.random.default_rng(7), dup_rate=0.0)
    assert len(plain) == len(indices) and all(t is None for _, t in plain)


# -- telemetry parsing ----------------------------------------------------------


def test_parse_observations_filters_unlabeled_and_identity_rows(tmp_path):
    rows = [
        {"sem_entry_id": "e1", "sim_score": 0.95, "sem_shadow_correct": True},
        {"sem_entry_id": "e1", "sim_score": 0.85, "sem_shadow_correct": False},
        # identity bucket: governed by verified-duplicate admission, not thresholds
        {"sem_entry_id": "e1", "sim_score": 1.0000001, "sem_shadow_correct": True},
        {"sem_entry_id": None, "sim_score": 0.5, "sem_shadow_correct": None},  # empty index
        {"route": "exact_cache"},  # legacy Phase 1/2 row
    ]
    p = tmp_path / "t.jsonl"
    p.write_text("\n".join(__import__("json").dumps(r) for r in rows))
    obs, meta = parse_observations(p)
    assert meta == {"rows_total": 5, "rows_used": 2, "rows_identity_bucket": 1,
                    "rows_skipped": 2}
    sims, correct = obs["e1"]
    assert sims.tolist() == [0.95, 0.85] and correct.tolist() == [True, False]
