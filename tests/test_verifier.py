"""Unit tests for the cascade verifier: features, params round-trip, τ gate,
and offline cascade cost/quality accounting."""

from __future__ import annotations

import numpy as np
import pytest

from routing.cascade import evaluate_cascade
from routing.data import RoutingDataset
from routing.verifier import VerifierParams, verifier_features


def make_params(dim: int = 6, hidden: int = 4, seed: int = 0) -> VerifierParams:
    rng = np.random.default_rng(seed)
    return VerifierParams(
        w1=rng.normal(size=(4 * dim, hidden)).astype(np.float32),
        b1=rng.normal(size=hidden).astype(np.float32),
        w2=rng.normal(size=hidden).astype(np.float32),
        b2=0.05,
        embed_model="test-embed",
    )


def test_feature_builder_shapes():
    v_q = np.random.default_rng(1).normal(size=(3, 6)).astype(np.float32)
    v_a = np.random.default_rng(2).normal(size=(3, 6)).astype(np.float32)
    x = verifier_features(v_q, v_a)
    assert x.shape == (3, 24)
    np.testing.assert_allclose(x[:, :6], v_q)
    np.testing.assert_allclose(x[:, 6:12], v_a)
    np.testing.assert_allclose(x[:, 12:18], v_q * v_a)
    np.testing.assert_allclose(x[:, 18:], np.abs(v_q - v_a))
    # single pair
    assert verifier_features(v_q[0], v_a[0]).shape == (1, 24)


def test_params_save_load_roundtrip(tmp_path):
    params = make_params()
    params.save(tmp_path, extra_config={"tau_default": 0.6})
    loaded = VerifierParams.load(tmp_path)
    v_q = np.random.default_rng(3).normal(size=(5, 6)).astype(np.float32)
    v_a = np.random.default_rng(4).normal(size=(5, 6)).astype(np.float32)
    np.testing.assert_allclose(loaded.score(v_q, v_a), params.score(v_q, v_a), rtol=1e-6)


def test_scores_in_unit_interval():
    params = make_params(seed=7)
    v_q = np.random.default_rng(5).normal(size=(50, 6)).astype(np.float32)
    v_a = np.random.default_rng(6).normal(size=(50, 6)).astype(np.float32)
    g = params.score(v_q, v_a)
    assert g.shape == (50,)
    assert np.all((g >= 0) & (g <= 1))  # float32 sigmoid may saturate to exactly 0/1


def test_cascade_accounting():
    """p ≥ α → strong cost; weak accepted → weak cost; escalated → weak + strong."""
    ds = RoutingDataset(
        prompts=["a", "b", "c"],
        eval_names=np.array(["e"] * 3),
        model_names=("strong", "weak"),
        quality=np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 0.2]]),  # cols: strong, weak
        cost=np.array([[0.010, 0.001]] * 3),
        weak_idx=1,
        strong_idx=0,
    )
    probs = np.array([0.9, 0.1, 0.2])  # a → routed strong; b, c → weak tier
    g = np.array([0.9, 0.8, 0.1])  # b passes the gate; c escalates
    pt = evaluate_cascade(ds, probs, g, alpha=0.5, tau=0.5)

    assert pt.cost_per_query == pytest.approx((0.010 + 0.001 + (0.001 + 0.010)) / 3)
    assert pt.mean_quality == pytest.approx((1.0 + 1.0 + 1.0) / 3)  # c served by strong
    assert pt.strong_fraction == pytest.approx(2 / 3)
    assert pt.routed_strong_fraction == pytest.approx(1 / 3)
    assert pt.escalation_rate == pytest.approx(1 / 2)  # 1 of 2 weak-tier queries


def test_gate_boundary_accepts_at_tau():
    """Spec §2.2: return aᵢ iff g ≥ τᵢ — the boundary itself passes."""
    ds = RoutingDataset(
        prompts=["a"], eval_names=np.array(["e"]), model_names=("strong", "weak"),
        quality=np.array([[1.0, 0.0]]), cost=np.array([[0.010, 0.001]]),
        weak_idx=1, strong_idx=0,
    )
    pt = evaluate_cascade(ds, np.array([0.0]), np.array([0.5]), alpha=0.9, tau=0.5)
    assert pt.escalation_rate == 0.0
    assert pt.cost_per_query == pytest.approx(0.001)
