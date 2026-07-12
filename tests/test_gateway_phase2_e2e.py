"""End-to-end Phase 2 flow: router decision, cascade verification, escalation,
headers, telemetry — over synthetic artifacts crafted to force known decisions.

The fixture builds real MiniLM embeddings of the test prompts/answers and
derives router/verifier weights whose logits are ±20 by construction: the hard
prompt routes strong, the easy prompts route weak; the "good" answer passes
g(·), the "bad" answer fails it and escalates. No trained artifacts needed.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from gateway.backends import BackendResult, estimate_tokens
from gateway.config import GatewayConfig
from gateway.schemas import prompt_text
from routing.learned import MFParams
from routing.verifier import VerifierParams
from tests.conftest import TEST_REDIS_URL, requires_redis

pytestmark = requires_redis

HARD_PROMPT = "Prove that every finite integral domain is a field."
EASY_PASS_PROMPT = "Name the capital city of Japan."
EASY_FAIL_PROMPT = "Describe how to boil an egg for breakfast."

GOOD_ANSWER = "Tokyo is the capital city of Japan."
BAD_ANSWER = "Purple elephants dance on Tuesdays."
STRONG_ANSWER = "This is the strong model's definitive answer."

WEAK_COST, STRONG_COST = 0.001, 0.010


class ScriptedBackend:
    """Weak tier answers from a per-prompt script; strong tier always definitive."""

    name = "scripted"

    def __init__(self) -> None:
        self.calls: list[str] = []
        self._weak_script = {EASY_PASS_PROMPT: GOOD_ANSWER, EASY_FAIL_PROMPT: BAD_ANSWER}

    async def generate(self, model, messages):
        self.calls.append(model)
        prompt = prompt_text(messages)
        if model == "stub-strong":
            text, cost = STRONG_ANSWER, STRONG_COST
        else:
            text, cost = self._weak_script.get(prompt, GOOD_ANSWER), WEAK_COST
        return BackendResult(
            text=text, model=model,
            prompt_tokens=estimate_tokens(prompt), completion_tokens=estimate_tokens(text),
            cost_usd=cost, tokens_estimated=True,
        )


def scaled_linear(u: np.ndarray, pos: np.ndarray, negs: list[np.ndarray]) -> tuple[np.ndarray, float]:
    """Scale/bias a direction u so pos scores logit +20 and every neg ≤ −20."""
    z_pos = float(pos @ u)
    z_neg = max(float(n @ u) for n in negs)
    margin = (z_pos - z_neg) / 2
    assert margin > 1e-3, "test embeddings do not separate — pick more distinct texts"
    scale = 20.0 / margin
    bias = -scale * (z_pos + z_neg) / 2
    return (scale * u).astype(np.float32), bias


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory, embedder):
    root = tmp_path_factory.mktemp("artifacts")
    v_hard = embedder.encode_sync(HARD_PROMPT)
    v_easy = [embedder.encode_sync(EASY_PASS_PROMPT), embedder.encode_sync(EASY_FAIL_PROMPT)]
    v_good, v_bad = embedder.encode_sync(GOOD_ANSWER), embedder.encode_sync(BAD_ANSWER)
    dim = len(v_hard)

    # Router: linear direction separating hard from both easy prompts.
    w, b = scaled_linear(v_hard - (v_easy[0] + v_easy[1]) / 2, v_hard, v_easy)
    MFParams(w=w, b=b, embed_model=embedder.model_name).save(
        root / "router",
        extra_config={"alpha_default": 0.5, "weak_model": "stub-weak", "strong_model": "stub-strong"},
    )

    # Verifier: exact linear net via paired ReLU units, sensitive only to the
    # answer block of the features; good answer → ≈1, bad answer → ≈0.
    u_full = np.zeros(4 * dim, dtype=np.float32)
    u_full[dim : 2 * dim] = v_good - v_bad
    x_good = np.concatenate([v_hard * 0, v_good, v_hard * 0, v_hard * 0])  # only answer block matters
    x_bad = np.concatenate([v_hard * 0, v_bad, v_hard * 0, v_hard * 0])
    u_scaled, b2 = scaled_linear(u_full, x_good, [x_bad])
    VerifierParams(
        w1=np.column_stack([u_scaled, -u_scaled]),
        b1=np.zeros(2, dtype=np.float32),
        w2=np.array([1.0, -1.0], dtype=np.float32),  # relu(z) − relu(−z) = z
        b2=b2,
        embed_model=embedder.model_name,
    ).save(
        root / "verifier",
        extra_config={"tau_default": 0.5, "alpha_cascade_default": 0.5},
    )
    return root


@pytest.fixture
def gw(tmp_path, artifacts):
    import redis

    redis.Redis.from_url(TEST_REDIS_URL).flushdb()
    cfg = GatewayConfig(
        redis_url=TEST_REDIS_URL,
        semantic_index_path="",
        telemetry_path=str(tmp_path / "telemetry.jsonl"),
        artifacts_dir=str(artifacts),
    )
    from gateway.app import create_app

    backend = ScriptedBackend()
    app = create_app(cfg, backend=backend)
    with TestClient(app) as c:
        c.backend = backend
        c.telemetry_path = tmp_path / "telemetry.jsonl"
        yield c


def body(content: str) -> dict:
    return {"model": "any-model", "messages": [{"role": "user", "content": content}]}


def test_hard_prompt_routes_strong(gw):
    r = gw.post("/v1/chat/completions", json=body(HARD_PROMPT))
    assert r.status_code == 200
    assert r.headers["x-gateway-route"] == "model:stub-strong"
    assert float(r.headers["x-gateway-router-prob"]) > 0.99
    assert "x-gateway-verifier-score" not in r.headers  # no cascade on the strong path
    assert "x-gateway-escalated" not in r.headers
    assert r.json()["choices"][0]["message"]["content"] == STRONG_ANSWER
    assert gw.backend.calls == ["stub-strong"]


def test_weak_answer_passes_verifier(gw):
    r = gw.post("/v1/chat/completions", json=body(EASY_PASS_PROMPT))
    assert r.headers["x-gateway-route"] == "model:stub-weak"
    assert float(r.headers["x-gateway-router-prob"]) < 0.01
    assert float(r.headers["x-gateway-verifier-score"]) > 0.99
    assert "x-gateway-escalated" not in r.headers
    assert r.json()["choices"][0]["message"]["content"] == GOOD_ANSWER
    assert gw.backend.calls == ["stub-weak"]


def test_failing_answer_escalates(gw):
    r = gw.post("/v1/chat/completions", json=body(EASY_FAIL_PROMPT))
    assert r.headers["x-gateway-route"] == "model:stub-strong"
    assert float(r.headers["x-gateway-router-prob"]) < 0.01  # routed weak first
    assert float(r.headers["x-gateway-verifier-score"]) < 0.01
    assert r.headers["x-gateway-escalated"] == "1"
    assert r.json()["choices"][0]["message"]["content"] == STRONG_ANSWER
    assert gw.backend.calls == ["stub-weak", "stub-strong"]  # both tiers paid


def test_stats_and_telemetry_accounting(gw):
    gw.post("/v1/chat/completions", json=body(HARD_PROMPT))
    gw.post("/v1/chat/completions", json=body(EASY_PASS_PROMPT))
    gw.post("/v1/chat/completions", json=body(EASY_FAIL_PROMPT))

    stats = gw.get("/stats").json()
    assert stats["requests"] == 3
    assert stats["totals"]["escalations"] == 1
    # strong + weak + (weak wasted + strong)
    assert stats["totals"]["cost_usd"] == pytest.approx(STRONG_COST + WEAK_COST + WEAK_COST + STRONG_COST)
    assert stats["totals"]["cost_wasted_usd"] == pytest.approx(WEAK_COST)

    rows = [json.loads(l) for l in gw.telemetry_path.read_text().splitlines()]
    assert [r["router_decision"] for r in rows] == ["strong", "weak", "weak"]
    assert [r["escalated"] for r in rows] == [False, False, True]
    assert rows[0]["verifier_score"] is None
    assert rows[1]["verifier_score"] > 0.99 and rows[2]["verifier_score"] < 0.01
    assert all(r["router_alpha"] == 0.5 for r in rows)
    assert rows[2]["cost_usd"] == pytest.approx(WEAK_COST + STRONG_COST)
    assert rows[2]["cost_wasted_usd"] == pytest.approx(WEAK_COST)


def test_escalated_answer_is_cached_not_the_weak_one(gw):
    gw.post("/v1/chat/completions", json=body(EASY_FAIL_PROMPT))
    r2 = gw.post("/v1/chat/completions", json=body(EASY_FAIL_PROMPT))
    assert r2.headers["x-gateway-route"] == "exact_cache"
    assert r2.json()["choices"][0]["message"]["content"] == STRONG_ANSWER  # served, not rejected weak


def test_router_disabled_is_phase1_behavior(tmp_path, artifacts):
    import redis

    redis.Redis.from_url(TEST_REDIS_URL).flushdb()
    from gateway.app import create_app
    from gateway.backends import EchoBackend

    cfg = GatewayConfig(
        redis_url=TEST_REDIS_URL, semantic_index_path="", telemetry_path="",
        artifacts_dir=str(artifacts), router_enabled=False,
    )
    with TestClient(create_app(cfg, backend=EchoBackend())) as c:
        r = c.post("/v1/chat/completions", json=body(HARD_PROMPT))
        assert r.headers["x-gateway-route"] == "model:echo-any-model"  # requested model honored
        assert "x-gateway-router-prob" not in r.headers
        assert "x-gateway-verifier-score" not in r.headers
