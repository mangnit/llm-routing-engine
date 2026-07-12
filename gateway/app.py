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
from .cache import Embedder, ExactCache, SemanticCache
from .cache.exact import exact_key
from .config import GatewayConfig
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
        trace.sim_threshold = state.semantic.threshold

        # [1] Exact cache — O(1)
        key = exact_key(req.model, [m.model_dump(include={"role", "content"}) for m in req.messages], req.sampling_params())
        payload = await state.exact.get(key)
        if payload is not None:
            trace.route, trace.cache_layer = ROUTE_EXACT, "exact"
            return _serve_payload(payload, req, trace, state.telemetry, response)

        # [2] Semantic cache — embed + top-1 cosine ≥ θ
        probe = await state.semantic.lookup(text)
        trace.sim_score = probe.sim
        if probe.payload is not None:
            trace.route, trace.cache_layer = ROUTE_SEMANTIC, "semantic"
            return _serve_payload(probe.payload, req, trace, state.telemetry, response)

        # [5] Model backend (Phase 2 inserts the router decision here)
        result = await state.backend.generate(req.model, req.messages)
        trace.route = route_model(result.model)
        trace.model_served = result.model
        trace.replay_hit = result.replay_hit
        trace.tokens_estimated = result.tokens_estimated
        trace.prompt_tokens, trace.completion_tokens = result.prompt_tokens, result.completion_tokens
        trace.total_tokens = result.prompt_tokens + result.completion_tokens
        trace.cost_usd = result.cost_usd

        payload = {
            "text": result.text,
            "model": result.model,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "cost_usd": result.cost_usd,
            "tokens_estimated": result.tokens_estimated,
        }
        # Don't poison the caches with replay stubs for prompts RouterBench lacks.
        if result.replay_hit is not False:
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
