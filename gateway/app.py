"""FastAPI gateway: OpenAI-compatible ``/v1/chat/completions`` over the dual cache.

This module only orchestrates — request flow is exact cache → semantic cache →
model backend (the architecture's off-ramp ordering, ramps [1] → [2] → [5];
Phase 2 inserts the router [3] between the semantic miss and the backend call).
Caches, backend, and telemetry are constructed in the lifespan and shared via
``app.state``; all of them are plain objects with no FastAPI knowledge.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

import redis.asyncio as aioredis
from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from .backends import ModelBackend, ReplayBackend
from .cache import Embedder, ExactCache, SemanticCache, SemanticLookup, load_thresholds
from .cache.exact import exact_key
from .config import GatewayConfig
from .router import TIER_WEAK, RouterGate
from .verifier import VerifierGate
from .schemas import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChunkChoice,
    DeltaMessage,
    build_response,
    prompt_text,
)
from .telemetry import ROUTE_EXACT, ROUTE_SEMANTIC, RequestTrace, TelemetryLogger, route_model

_STREAM_CHUNK_CHARS = 64
_DASHBOARD_FILE = Path(__file__).parent / "dashboard.html"


def _build_gates(cfg: GatewayConfig, embedder: Embedder) -> tuple[RouterGate | None, VerifierGate | None]:
    """Load the Phase 2 gates from artifacts; degrade gracefully to Phase 1.

    α precedence: GATEWAY_ROUTER_ALPHA env > the cascade-calibrated joint α
    (verifier config, when the cascade is on — the cascade shifts the frontier,
    so its operating point differs from the router-only one) > router-only α.
    """
    if not cfg.router_enabled:
        print("[gateway] router disabled by config — Phase 1 behavior (cache → backend)")
        return None, None
    router_dir = Path(cfg.artifacts_dir) / "router"
    verifier_dir = Path(cfg.artifacts_dir) / "verifier"
    if not (router_dir / "weights.npz").exists():
        print(f"[gateway] WARNING: no router artifacts at {router_dir} — run scripts/train_router.py; "
              "falling back to Phase 1 behavior")
        return None, None

    verifier: VerifierGate | None = None
    alpha = cfg.router_alpha
    if cfg.cascade_enabled and (verifier_dir / "weights.npz").exists():
        verifier = VerifierGate.load(verifier_dir, embedder, tau=cfg.verifier_tau)
        if alpha is None:
            from routing.learned import load_json_config

            alpha = load_json_config(verifier_dir).get("alpha_cascade_default")
    elif cfg.cascade_enabled:
        print(f"[gateway] WARNING: cascade enabled but no verifier artifacts at {verifier_dir} — "
              "run scripts/train_verifier.py; routing without a cascade")

    router = RouterGate.load(router_dir, alpha=alpha, weak_model=cfg.weak_model, strong_model=cfg.strong_model)
    print(f"[gateway] router up: α={router.alpha:.4f} weak={router.weak_model} strong={router.strong_model}"
          + (f" | cascade τ={verifier.tau:.4f}" if verifier else " | cascade off"))
    return router, verifier


def _load_vcache_thresholds(cfg: GatewayConfig, semantic: SemanticCache) -> None:
    """Phase 3: install calibrated per-entry admission bounds; degrade gracefully.

    Flag off or artifact missing ⇒ the static global θ — this is the
    static-vs-adaptive ablation switch, mirroring the router's degrade pattern.
    """
    if not cfg.vcache_enabled:
        print(f"[gateway] vCache disabled by config — static semantic threshold θ={cfg.semantic_threshold}")
        return
    path = Path(cfg.vcache_thresholds_path) if cfg.vcache_thresholds_path else None
    if path is None or not path.exists():
        print(f"[gateway] WARNING: no vCache thresholds at {path} — run scripts/calibrate_vcache.py; "
              "using the static semantic threshold")
        return
    per_entry, fallback, meta = load_thresholds(path)
    semantic.set_thresholds(per_entry, fallback)
    delta = meta.get("delta")
    if delta is not None and abs(delta - cfg.vcache_delta) > 1e-9:
        print(f"[gateway] WARNING: thresholds artifact calibrated at δ={delta} but "
              f"GATEWAY_VCACHE_DELTA={cfg.vcache_delta} — serving the artifact's δ")
    print(f"[gateway] vCache up: {len(per_entry)} per-entry thresholds "
          f"(δ={delta}, fallback θ_safe={fallback}) from {path}")


def _normalize_answer(text: str) -> str:
    """Response-equivalence normalization: collapse whitespace + casefold."""
    return " ".join(text.split()).casefold()


async def _shadow_correct(state, probe: SemanticLookup, req: ChatCompletionRequest) -> bool | None:
    """Would serving the nearest cached neighbor match a fresh model call?

    Calibration-only labeling (GATEWAY_SEMCACHE_SHADOW): ground truth is what
    the backend says for *this* query under the model that produced the cached
    answer — with the replay backend a local lookup, no cost, no cache writes.
    None when no label is possible (dangling payload or replay-miss stub).
    """
    payload = probe.payload
    if payload is None and probe.entry_id is not None:
        payload = await state.semantic.get_payload(probe.entry_id)
    if payload is None:
        return None
    truth = await state.backend.generate(payload["model"], req.messages)
    if truth.replay_hit is False:  # prompt unknown to RouterBench — no ground truth
        return None
    return _normalize_answer(payload["text"]) == _normalize_answer(truth.text)


def _make_backend(config: GatewayConfig) -> ModelBackend:
    if config.backend == "replay":
        return ReplayBackend(Path(config.data_dir), default_hint=config.default_model_hint)
    if config.backend == "echo":
        from .backends import EchoBackend

        return EchoBackend()
    raise ValueError(f"unknown backend {config.backend!r} (expected 'replay' or 'echo')")


def create_app(config: GatewayConfig | None = None, backend: ModelBackend | None = None) -> FastAPI:
    cfg = config or GatewayConfig.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.config = cfg
        app.state.redis = aioredis.from_url(cfg.redis_url)
        await app.state.redis.ping()  # fail fast with a clear error if Redis is down

        embedder = Embedder(cfg.embed_model)
        await embedder.warmup()
        app.state.exact = ExactCache(app.state.redis, namespace=cfg.exact_namespace)
        app.state.semantic = SemanticCache(
            app.state.redis,
            embedder,
            threshold=cfg.semantic_threshold,
            index_path=cfg.index_file,
            namespace=cfg.semantic_namespace,
        )
        app.state.semantic.load()
        if cfg.cache_enabled:
            _load_vcache_thresholds(cfg, app.state.semantic)
        else:
            print("[gateway] caches disabled by config — every request goes to router/backend")
        app.state.embedder = embedder
        app.state.router_gate, app.state.verifier_gate = _build_gates(cfg, embedder)
        app.state.backend = backend or _make_backend(cfg)
        app.state.telemetry = TelemetryLogger(cfg.telemetry_file)
        print(f"[gateway] up: backend={app.state.backend.name} θ={cfg.semantic_threshold} redis={cfg.redis_url}")
        yield
        app.state.semantic.save()
        await app.state.redis.aclose()

    app = FastAPI(title="LLM Routing Gateway", lifespan=lifespan)

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request, req: ChatCompletionRequest, response: Response):
        trace = RequestTrace.begin(
            request_id=uuid.uuid4().hex[:16], model_requested=req.model, stream=req.stream
        )
        state = request.app.state
        text = prompt_text(req.messages)
        key = exact_key(req.model, [m.model_dump(include={"role", "content"}) for m in req.messages], req.sampling_params())
        if cfg.cache_enabled:
            trace.sim_threshold = state.semantic.threshold

            # [1] Exact cache — O(1)
            payload = await state.exact.get(key)
            if payload is not None:
                trace.route, trace.cache_layer = ROUTE_EXACT, "exact"
                return _serve_payload(payload, req, trace, state.telemetry, response)

            # [2] Semantic cache — embed + top-1 cosine ≥ the entry's admission
            # bound (calibrated per-entry when vCache thresholds are loaded).
            probe = await state.semantic.lookup(text)
            trace.sim_score = probe.sim
            trace.sem_entry_id = probe.entry_id
            trace.sem_threshold_source = probe.threshold_source
            if probe.threshold is not None:
                trace.sim_threshold = probe.threshold
            if cfg.semcache_shadow and probe.entry_id is not None:
                trace.sem_shadow_correct = await _shadow_correct(state, probe, req)
            if probe.payload is not None:
                trace.route, trace.cache_layer = ROUTE_SEMANTIC, "semantic"
                return _serve_payload(probe.payload, req, trace, state.telemetry, response)

        # [3] Predictive router — pick the tier before any generation (spec §2.1)
        gate: RouterGate | None = state.router_gate
        target_model = req.model  # advisory once the router is on
        v_q = None
        if gate is not None:
            v_q = await state.embedder.encode(text)
            tier, prob = gate.decide(v_q)
            trace.router_prob, trace.router_alpha, trace.router_decision = prob, gate.alpha, tier
            target_model = gate.weak_model if tier == TIER_WEAK else gate.strong_model

        # [5] Model backend
        result = await state.backend.generate(target_model, req.messages)

        # [4] Cascade verifier — weak tier only: accept iff g(q, a) ≥ τ, else
        # escalate to strong (spec §2.2). Replay stubs carry no real answer to
        # score, so they skip the gate (they are never cached either).
        verifier: VerifierGate | None = state.verifier_gate
        if (
            gate is not None
            and verifier is not None
            and trace.router_decision == TIER_WEAK
            and result.replay_hit is not False
        ):
            g = await verifier.score(v_q, result.text)
            trace.verifier_score, trace.verifier_tau = g, verifier.tau
            if not verifier.passes(g):
                trace.escalated = True
                trace.cost_wasted_usd = result.cost_usd  # weak call already paid for
                result = await state.backend.generate(gate.strong_model, req.messages)

        trace.route = route_model(result.model)
        trace.model_served = result.model
        trace.replay_hit = result.replay_hit
        trace.tokens_estimated = result.tokens_estimated
        trace.prompt_tokens, trace.completion_tokens = result.prompt_tokens, result.completion_tokens
        trace.total_tokens = result.prompt_tokens + result.completion_tokens
        # What the request actually cost: the served call plus any discarded
        # weak call (honest cascade accounting, spec §2.2).
        trace.cost_usd = result.cost_usd + trace.cost_wasted_usd

        payload = {
            "text": result.text,
            "model": result.model,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "cost_usd": result.cost_usd,
            "tokens_estimated": result.tokens_estimated,
        }
        # Don't poison the caches with replay stubs for prompts RouterBench lacks.
        if cfg.cache_enabled and result.replay_hit is not False:
            await state.exact.put(key, payload)
            await state.semantic.add(text, payload)

        completion = build_response(result.text, result.model, result.prompt_tokens, result.completion_tokens)
        if req.stream:
            return _stream(completion, trace, state.telemetry)
        for k, v in _route_headers(trace).items():
            response.headers[k] = v
        trace.finish()
        state.telemetry.record(trace)
        return completion

    @app.get("/stats")
    async def stats(request: Request):
        s = request.app.state.telemetry.stats()
        s["semantic_cache_entries"] = request.app.state.semantic.size
        s["backend"] = request.app.state.backend.name
        return s

    @app.get("/healthz")
    async def healthz(request: Request):
        try:
            await request.app.state.redis.ping()
        except Exception as exc:  # noqa: BLE001 — health checks report, not raise
            return JSONResponse({"status": "degraded", "redis": str(exc)}, status_code=503)
        return {"status": "ok", "backend": request.app.state.backend.name}

    @app.get("/dashboard")
    async def dashboard():
        return HTMLResponse(_DASHBOARD_FILE.read_text(encoding="utf-8"))

    return app


def _payload_response(payload: dict, trace: RequestTrace) -> ChatCompletionResponse:
    """Rehydrate a cached payload into a fresh OpenAI-shaped response + fill the trace."""
    trace.model_served = payload["model"]
    trace.prompt_tokens = payload["prompt_tokens"]
    trace.completion_tokens = payload["completion_tokens"]
    trace.total_tokens = payload["prompt_tokens"] + payload["completion_tokens"]
    trace.tokens_estimated = payload.get("tokens_estimated", False)
    trace.cost_usd = 0.0
    trace.cost_saved_usd = payload.get("cost_usd", 0.0)
    return build_response(payload["text"], payload["model"], payload["prompt_tokens"], payload["completion_tokens"])


def _route_headers(trace: RequestTrace) -> dict[str, str]:
    headers = {"x-gateway-route": trace.route}
    if trace.sim_score is not None:
        headers["x-gateway-sim"] = f"{trace.sim_score:.4f}"
        if trace.sim_threshold is not None:
            headers["x-gateway-sim-threshold"] = f"{trace.sim_threshold:.4f}"
    if trace.router_prob is not None:
        headers["x-gateway-router-prob"] = f"{trace.router_prob:.4f}"
    if trace.verifier_score is not None:
        headers["x-gateway-verifier-score"] = f"{trace.verifier_score:.4f}"
    if trace.escalated:
        headers["x-gateway-escalated"] = "1"
    return headers


def _serve_payload(
    payload: dict,
    req: ChatCompletionRequest,
    trace: RequestTrace,
    telemetry: TelemetryLogger,
    response: Response,
):
    completion = _payload_response(payload, trace)
    if req.stream:
        return _stream(completion, trace, telemetry)
    for k, v in _route_headers(trace).items():
        response.headers[k] = v
    trace.finish()
    telemetry.record(trace)
    return completion


def _stream(response: ChatCompletionResponse, trace: RequestTrace, telemetry: TelemetryLogger) -> StreamingResponse:
    """SSE-chunk a completed response (cached or replayed) OpenAI-style."""

    def chunk(delta: DeltaMessage, finish: str | None = None) -> str:
        c = ChatCompletionChunk(
            id=response.id,
            created=response.created,
            model=response.model,
            choices=[ChunkChoice(delta=delta, finish_reason=finish)],
        )
        return f"data: {c.model_dump_json()}\n\n"

    async def gen() -> AsyncIterator[str]:
        try:
            trace.mark_first_token()
            yield chunk(DeltaMessage(role="assistant", content=""))
            text = response.choices[0].message.content
            for i in range(0, len(text), _STREAM_CHUNK_CHARS):
                yield chunk(DeltaMessage(content=text[i : i + _STREAM_CHUNK_CHARS]))
            yield chunk(DeltaMessage(), finish="stop")
            yield "data: [DONE]\n\n"
        finally:
            trace.finish()
            telemetry.record(trace)

    return StreamingResponse(gen(), media_type="text/event-stream", headers=_route_headers(trace))
