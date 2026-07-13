"""End-to-end gateway flow over the EchoBackend: miss → exact hit → semantic hit,
streaming, /stats aggregates, and telemetry JSONL contents.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from gateway.backends import EchoBackend
from gateway.config import GatewayConfig
from tests.conftest import TEST_REDIS_URL, requires_redis

pytestmark = requires_redis

PROMPT = "What is the capital of France?"
NEAR_DUPLICATE = "what is the capital of France???"


def request_body(content: str, stream: bool = False) -> dict:
    return {"model": "gpt-4", "messages": [{"role": "user", "content": content}], "stream": stream}


@pytest.fixture
def client(tmp_path):
    import redis

    redis.Redis.from_url(TEST_REDIS_URL).flushdb()
    cfg = GatewayConfig(
        redis_url=TEST_REDIS_URL,
        semantic_index_path="",  # no persistence in tests
        telemetry_path=str(tmp_path / "telemetry.jsonl"),
        router_enabled=False,  # these tests pin Phase 1 cache behavior (ablation flag)
        vcache_enabled=False,  # ditto: static θ even once artifacts/cache_thresholds.json exists
    )
    from gateway.app import create_app

    app = create_app(cfg, backend=EchoBackend(cost_usd=0.001))
    with TestClient(app) as c:
        c.telemetry_path = tmp_path / "telemetry.jsonl"
        yield c


def test_miss_then_exact_then_semantic(client):
    # 1) cold: routed to the backend
    r1 = client.post("/v1/chat/completions", json=request_body(PROMPT))
    assert r1.status_code == 200
    body = r1.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert PROMPT in body["choices"][0]["message"]["content"]
    assert body["usage"]["total_tokens"] == body["usage"]["prompt_tokens"] + body["usage"]["completion_tokens"]
    assert r1.headers["x-gateway-route"].startswith("model:")

    # 2) identical request: exact cache
    r2 = client.post("/v1/chat/completions", json=request_body(PROMPT))
    assert r2.headers["x-gateway-route"] == "exact_cache"
    assert r2.json()["choices"][0]["message"]["content"] == body["choices"][0]["message"]["content"]

    # 3) near-duplicate: exact miss, semantic hit returning the original answer
    r3 = client.post("/v1/chat/completions", json=request_body(NEAR_DUPLICATE))
    assert r3.headers["x-gateway-route"] == "semantic_cache"
    assert float(r3.headers["x-gateway-sim"]) >= 0.90
    assert r3.json()["choices"][0]["message"]["content"] == body["choices"][0]["message"]["content"]


def test_streaming_sse(client):
    with client.stream("POST", "/v1/chat/completions", json=request_body(PROMPT, stream=True)) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        lines = [l for l in r.iter_lines() if l.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    chunks = [json.loads(l[len("data: "):]) for l in lines[:-1]]
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)
    text = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks)
    assert PROMPT in text
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


def test_stats_and_telemetry(client):
    client.post("/v1/chat/completions", json=request_body(PROMPT))
    client.post("/v1/chat/completions", json=request_body(PROMPT))
    client.post("/v1/chat/completions", json=request_body(NEAR_DUPLICATE))

    stats = client.get("/stats").json()
    assert stats["requests"] == 3
    assert stats["route_counts"]["exact_cache"] == 1
    assert stats["route_counts"]["semantic_cache"] == 1
    assert stats["hit_rate"]["overall"] == pytest.approx(2 / 3)
    assert stats["totals"]["cost_usd"] == pytest.approx(0.001)  # one backend call
    assert stats["totals"]["cost_saved_usd"] == pytest.approx(0.002)  # two avoided
    assert stats["latency"]["p99_ms"] is not None
    assert stats["semantic_cache_entries"] == 1

    rows = [json.loads(l) for l in client.telemetry_path.read_text().splitlines()]
    assert [r["route"] for r in rows[:1]] and rows[0]["route"].startswith("model:")
    assert [r["route"] for r in rows[1:]] == ["exact_cache", "semantic_cache"]
    required = {
        "request_id", "ts", "route", "model_requested", "model_served", "sim_score",
        "sim_threshold", "prompt_tokens", "completion_tokens", "cost_usd",
        "cost_saved_usd", "ttft_ms", "total_ms", "stream", "status_code",
    }
    for row in rows:
        assert required <= row.keys()
        assert row["total_ms"] > 0 and row["ttft_ms"] is not None
    assert rows[2]["sim_score"] >= 0.90 and rows[2]["sim_threshold"] == 0.90


def test_healthz(client):
    r = client.get("/healthz")
    assert r.status_code == 200 and r.json()["status"] == "ok"


@pytest.fixture
def cacheless_client(tmp_path):
    import redis

    redis.Redis.from_url(TEST_REDIS_URL).flushdb()
    cfg = GatewayConfig(
        redis_url=TEST_REDIS_URL,
        semantic_index_path="",
        telemetry_path=str(tmp_path / "telemetry.jsonl"),
        router_enabled=False,
        vcache_enabled=False,
        cache_enabled=False,  # Phase 4 ablation: no cache ramps at all
    )
    from gateway.app import create_app

    app = create_app(cfg, backend=EchoBackend(cost_usd=0.001))
    with TestClient(app) as c:
        c.telemetry_path = tmp_path / "telemetry.jsonl"
        yield c


def test_cache_disabled_bypasses_both_layers(cacheless_client):
    import redis

    # The exact repeat + near-duplicate that hit exact/semantic in the default
    # config must all reach the backend when caches are off.
    for content in (PROMPT, PROMPT, NEAR_DUPLICATE):
        r = cacheless_client.post("/v1/chat/completions", json=request_body(content))
        assert r.status_code == 200
        assert r.headers["x-gateway-route"].startswith("model:")
        assert "x-gateway-sim" not in r.headers  # semantic layer never probed

    stats = cacheless_client.get("/stats").json()
    assert stats["requests"] == 3
    assert "exact_cache" not in stats["route_counts"]
    assert "semantic_cache" not in stats["route_counts"]
    assert stats["totals"]["cost_usd"] == pytest.approx(0.003)  # every call paid
    assert stats["totals"]["cost_saved_usd"] == 0.0
    assert stats["semantic_cache_entries"] == 0  # no writes either

    rows = [json.loads(l) for l in cacheless_client.telemetry_path.read_text().splitlines()]
    assert all(r["cache_layer"] is None and r["sim_score"] is None for r in rows)
    # No exact:* keys were written for any of the three requests.
    assert not list(redis.Redis.from_url(TEST_REDIS_URL).scan_iter(match="exact:*"))
