"""Per-request telemetry: what route was taken, what it cost, how long it took.

Deliberately decoupled: this module knows nothing about FastAPI, Redis, or the
caches — the request handler fills a ``RequestTrace`` with what happened and
hands it to ``TelemetryLogger.record``. Traces are finalized handler-side
(rather than in ASGI middleware) because for streaming responses only the
generator knows TTFT and true end-of-stream time.

Storage: one JSONL line per request (append-only, crash-safe enough for a
prototype) plus an in-memory ring buffer feeding ``/stats`` aggregates.
Percentiles are computed over the ring buffer window; counters and cost totals
are running totals since process start.
"""

from __future__ import annotations

import json
import threading
import time
from collections import Counter, deque
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

ROUTE_EXACT = "exact_cache"
ROUTE_SEMANTIC = "semantic_cache"


def route_model(model: str) -> str:
    return f"model:{model}"


@dataclass
class RequestTrace:
    """Everything logged for one request through the gateway."""

    request_id: str
    ts: float  # epoch seconds, request arrival
    model_requested: str
    route: str = "error"  # exact_cache | semantic_cache | model:<name> | error
    model_served: str | None = None
    cache_layer: str | None = None  # "exact" | "semantic" | None
    sim_score: float | None = None  # best cosine sim seen at the semantic layer
    sim_threshold: float | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    tokens_estimated: bool = False
    cost_usd: float = 0.0  # what this request actually cost
    cost_saved_usd: float = 0.0  # backend cost avoided by a cache hit
    ttft_ms: float | None = None
    total_ms: float = 0.0
    stream: bool = False
    replay_hit: bool | None = None  # False = prompt unknown to RouterBench (stub reply)
    status_code: int = 200
    # Phase 2: router decision + cascade verifier (None/False when the router
    # is disabled or the request was served from a cache).
    router_prob: float | None = None  # P_θ(strong ≻ weak | q)
    router_alpha: float | None = None
    router_decision: str | None = None  # "weak" | "strong"
    verifier_score: float | None = None  # g(q, a) for weak-tier answers
    verifier_tau: float | None = None
    escalated: bool = False  # weak answer rejected by g → strong served
    cost_wasted_usd: float = 0.0  # the discarded weak call's cost (⊂ cost_usd)
    # Phase 3: adaptive semantic cache. sim_threshold above is the *applied*
    # per-entry bound once vCache thresholds are loaded (static θ otherwise).
    sem_entry_id: str | None = None  # top-1 neighbor in the semantic index (hit or miss)
    sem_threshold_source: str | None = None  # "static" | "entry" | "fallback"
    sem_shadow_correct: bool | None = None  # shadow mode: would the neighbor's answer match a fresh call?
    _t0: float = field(default=0.0, repr=False)

    @classmethod
    def begin(cls, request_id: str, model_requested: str, stream: bool) -> RequestTrace:
        return cls(
            request_id=request_id,
            ts=time.time(),
            model_requested=model_requested,
            stream=stream,
            _t0=time.perf_counter(),
        )

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self._t0) * 1000.0

    def mark_first_token(self) -> None:
        if self.ttft_ms is None:
            self.ttft_ms = self.elapsed_ms()

    def finish(self) -> None:
        self.total_ms = self.elapsed_ms()
        if self.ttft_ms is None:  # non-streaming: first byte ≈ full response
            self.ttft_ms = self.total_ms

    def to_row(self) -> dict:
        row = asdict(self)
        row.pop("_t0")
        return row


class TelemetryLogger:
    """JSONL sink + running aggregates. Thread-safe; sync appends are fine at prototype QPS."""

    def __init__(self, path: Path | None, window: int = 2000) -> None:
        self._path = path
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._window: deque[dict] = deque(maxlen=window)
        self._route_counts: Counter[str] = Counter()
        self._totals = {
            "requests": 0,
            "cost_usd": 0.0,
            "cost_saved_usd": 0.0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "escalations": 0,
            "cost_wasted_usd": 0.0,
        }

    def record(self, trace: RequestTrace) -> None:
        row = trace.to_row()
        with self._lock:
            self._window.append(row)
            self._route_counts[trace.route] += 1
            self._totals["requests"] += 1
            self._totals["cost_usd"] += trace.cost_usd
            self._totals["cost_saved_usd"] += trace.cost_saved_usd
            self._totals["prompt_tokens"] += trace.prompt_tokens
            self._totals["completion_tokens"] += trace.completion_tokens
            self._totals["escalations"] += int(trace.escalated)
            self._totals["cost_wasted_usd"] += trace.cost_wasted_usd
            if self._path is not None:
                with self._path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def stats(self) -> dict:
        with self._lock:
            rows = list(self._window)
            route_counts = dict(self._route_counts)
            totals = dict(self._totals)

        n = totals["requests"]
        cache_hits = route_counts.get(ROUTE_EXACT, 0) + route_counts.get(ROUTE_SEMANTIC, 0)

        def latency_summary(values: list[float]) -> dict:
            if not values:
                return {"mean_ms": None, "p50_ms": None, "p99_ms": None}
            arr = np.asarray(values)
            return {
                "mean_ms": round(float(arr.mean()), 2),
                "p50_ms": round(float(np.percentile(arr, 50)), 2),
                "p99_ms": round(float(np.percentile(arr, 99)), 2),
            }

        by_route: dict[str, dict] = {}
        for route in sorted({r["route"] for r in rows}):
            by_route[route] = latency_summary([r["total_ms"] for r in rows if r["route"] == route])

        return {
            "requests": n,
            "route_counts": route_counts,
            "hit_rate": {
                "exact": route_counts.get(ROUTE_EXACT, 0) / n if n else 0.0,
                "semantic": route_counts.get(ROUTE_SEMANTIC, 0) / n if n else 0.0,
                "overall": cache_hits / n if n else 0.0,
            },
            "totals": {
                "cost_usd": round(totals["cost_usd"], 6),
                "cost_saved_usd": round(totals["cost_saved_usd"], 6),
                "prompt_tokens": totals["prompt_tokens"],
                "completion_tokens": totals["completion_tokens"],
                "escalations": totals["escalations"],
                "cost_wasted_usd": round(totals["cost_wasted_usd"], 6),
            },
            "latency": latency_summary([r["total_ms"] for r in rows]),
            "ttft": latency_summary([r["ttft_ms"] for r in rows if r["ttft_ms"] is not None]),
            "latency_by_route": by_route,
            "window": {"size": len(rows), "capacity": self._window.maxlen},
        }
