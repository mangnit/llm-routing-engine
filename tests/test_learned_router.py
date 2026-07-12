"""Unit tests for the MF router: params round-trip, decision rule, AUC helper."""

from __future__ import annotations

import numpy as np
import pytest

from routing.data import RoutingDataset
from routing.learned import LearnedRouter, MFParams, auc_score, preference_labels


def make_params(dim: int = 8, seed: int = 0) -> MFParams:
    rng = np.random.default_rng(seed)
    return MFParams(w=rng.normal(size=dim).astype(np.float32), b=0.1, embed_model="test-embed")


def test_params_save_load_roundtrip(tmp_path):
    params = make_params()
    params.save(tmp_path, extra_config={"alpha_default": 0.42})
    loaded = MFParams.load(tmp_path)
    assert loaded.embed_model == "test-embed"
    assert loaded.b == pytest.approx(params.b)
    np.testing.assert_allclose(loaded.w, params.w)

    vecs = np.random.default_rng(1).normal(size=(5, 8)).astype(np.float32)
    np.testing.assert_allclose(loaded.predict(vecs), params.predict(vecs), rtol=1e-6)


def test_predict_shapes_and_range():
    params = make_params()
    batch = np.random.default_rng(2).normal(size=(10, 8)).astype(np.float32)
    probs = params.predict(batch)
    assert probs.shape == (10,)
    assert np.all((probs > 0) & (probs < 1))
    # single vector is accepted too
    assert params.predict(batch[0]).shape == (1,)
    assert params.predict(batch[0])[0] == pytest.approx(probs[0])


def test_decision_rule_alpha_boundary():
    """Spec §2.1: route to strong iff P ≥ α — the boundary itself routes strong."""
    from gateway.router import RouterGate

    params = MFParams(w=np.zeros(4, dtype=np.float32), b=0.0, embed_model="t")
    v = np.ones(4, dtype=np.float32)  # zero weights → prob is exactly 0.5

    gate = RouterGate(params, alpha=0.5, weak_model="w", strong_model="s")
    tier, prob = gate.decide(v)
    assert prob == pytest.approx(0.5)
    assert tier == "strong"  # P ≥ α routes strong

    gate_above = RouterGate(params, alpha=0.5 + 1e-6, weak_model="w", strong_model="s")
    assert gate_above.decide(v)[0] == "weak"


def make_dataset(n: int = 6) -> RoutingDataset:
    rng = np.random.default_rng(3)
    quality = rng.random((n, 2))
    cost = np.column_stack([np.full(n, 0.01), np.full(n, 0.001)])  # strong first alphabetically
    return RoutingDataset(
        prompts=[f"q{i}" for i in range(n)],
        eval_names=np.array(["e"] * n),
        model_names=("a-strong", "b-weak"),
        quality=quality,
        cost=cost,
        weak_idx=1,
        strong_idx=0,
    )


def test_learned_router_protocol_with_precomputed_vecs():
    ds = make_dataset()
    params = make_params(dim=4, seed=4)
    vecs = np.random.default_rng(5).normal(size=(ds.n, 4)).astype(np.float32)
    router = LearnedRouter(params, vecs=vecs)
    scores = router.scores(ds)
    np.testing.assert_allclose(scores, params.predict(vecs))
    assert router.name == "learned-mf"


def test_preference_labels_ties_go_weak():
    ds = make_dataset()
    y = preference_labels(ds)
    np.testing.assert_array_equal(y, (ds.strong_quality > ds.weak_quality).astype(np.float32))
    # a constructed tie labels 0
    tie = RoutingDataset(
        prompts=["q"], eval_names=np.array(["e"]), model_names=("a", "b"),
        quality=np.array([[0.7, 0.7]]), cost=np.array([[0.01, 0.001]]),
        weak_idx=1, strong_idx=0,
    )
    assert preference_labels(tie)[0] == 0.0


def test_auc_score():
    y = np.array([1, 1, 0, 0], dtype=bool)
    assert auc_score(y, np.array([0.9, 0.8, 0.2, 0.1])) == pytest.approx(1.0)  # perfect
    assert auc_score(y, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(0.0)  # inverted
    assert auc_score(y, np.array([0.5, 0.5, 0.5, 0.5])) == pytest.approx(0.5)  # all tied
    assert np.isnan(auc_score(np.array([1, 1], dtype=bool), np.array([0.1, 0.2])))  # one class
