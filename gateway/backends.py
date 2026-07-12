"""Model backends: what answers a request once both caches miss.

``ModelBackend`` is a Protocol (mirroring ``routing.routers.Router``) so the
Phase 1 RouterBench replay, the test echo backend, and a future live-API
adapter are interchangeable without touching the gateway.

The ReplayBackend serves real model responses and real per-query costs from
the RouterBench 0-shot pickle — zero API spend, deterministic, consistent
with Phase 0. RouterBench does not record token counts (only derived cost),
so token counts are estimated at ~4 chars/token and flagged as estimates in
telemetry via ``BackendResult.tokens_estimated``.
"""

from __future__ import annotations

import ast
import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

from .schemas import ChatMessage, prompt_text

REPLAY_MISS_TEXT = (
    "[replay-miss] This prompt is not in RouterBench and no live backend is "
    "configured in Phase 1. Send a RouterBench prompt or plug in a live ModelBackend."
)


def estimate_tokens(text: str) -> int:
    """Crude ~4-chars/token estimate; RouterBench stores cost, not token counts."""
    return max(1, len(text) // 4)


def _unwrap_response(raw: object) -> str:
    """RouterBench response cells are str-serialized Python lists (turns); join them.

    Every ``|model_response`` cell in the 0-shot pickle is a string like
    ``"['A']"`` — parse it back and join multi-element lists, falling back to
    the raw string for anything ``literal_eval`` can't digest.
    """
    if isinstance(raw, (list, tuple)):
        return "\n\n".join(str(t) for t in raw)
    text = str(raw)
    if text.startswith(("['", '["')) and text.endswith(("']", '"]')):
        try:
            parsed = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return text
        if isinstance(parsed, (list, tuple)):
            return "\n\n".join(str(t) for t in parsed)
    return text


@dataclass(frozen=True)
class BackendResult:
    """One completed generation, with everything telemetry needs."""

    text: str
    model: str  # resolved model actually served
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    tokens_estimated: bool = False
    replay_hit: bool | None = None  # None = not a replay backend


class ModelBackend(Protocol):
    """Answers a prompt once both cache layers miss."""

    name: str

    async def generate(self, model: str, messages: Sequence[ChatMessage]) -> BackendResult: ...


class EchoBackend:
    """Dev/test backend: echoes the prompt back with a fixed synthetic cost."""

    name = "echo"

    def __init__(self, cost_usd: float = 0.001) -> None:
        self._cost = cost_usd

    async def generate(self, model: str, messages: Sequence[ChatMessage]) -> BackendResult:
        prompt = prompt_text(messages)
        text = f"[echo:{model}] {prompt}"
        return BackendResult(
            text=text,
            model=f"echo-{model}",
            prompt_tokens=estimate_tokens(prompt),
            completion_tokens=estimate_tokens(text),
            cost_usd=self._cost,
            tokens_estimated=True,
        )


class ReplayBackend:
    """Serves responses/costs recorded in RouterBench for known prompts.

    The requested model is resolved against the pickle's discovered models by
    case-insensitive substring (same convention as ``routing.data.select_pair``);
    an unresolvable model falls back to ``default_hint``. Unknown prompts get a
    clearly-marked stub reply at zero cost with ``replay_hit=False``.
    """

    name = "replay"

    def __init__(self, data_dir: Path, default_hint: str = "gpt-4") -> None:
        from routing.data import discover_schema, ensure_dataset, load_frame

        df = load_frame(ensure_dataset(data_dir))
        models = discover_schema(df)
        response_cols = {m: f"{m}|model_response" for m in models}
        missing = [c for c in response_cols.values() if c not in df.columns]
        if missing:
            raise RuntimeError(f"RouterBench schema changed: missing response columns {missing[:3]}...")

        keep = (
            ["prompt"]
            + [c for m, (_, c) in models.items()]  # |total_cost
            + list(response_cols.values())
        )
        self._df = df[keep].reset_index(drop=True)
        self._models = sorted(models)
        self._cost_col = {m: models[m][1] for m in models}
        self._resp_col = response_cols
        self._row_of = {str(p).strip(): i for i, p in enumerate(self._df["prompt"].tolist())}

        self._default = self._resolve(default_hint)
        if self._default is None:
            raise ValueError(f"default_hint {default_hint!r} matches no RouterBench model in {self._models}")
        print(f"[replay] {len(self._row_of)} prompts x {len(self._models)} models; default model: {self._default}")

    def _resolve(self, requested: str) -> str | None:
        hits = sorted(m for m in self._models if requested.lower() in m.lower())
        return hits[0] if hits else None

    def _lookup(self, model: str, prompt: str) -> BackendResult:
        resolved = self._resolve(model) or self._default
        row_idx = self._row_of.get(prompt.strip())
        if row_idx is None:
            return BackendResult(
                text=REPLAY_MISS_TEXT,
                model=resolved,
                prompt_tokens=estimate_tokens(prompt),
                completion_tokens=estimate_tokens(REPLAY_MISS_TEXT),
                cost_usd=0.0,
                tokens_estimated=True,
                replay_hit=False,
            )

        row = self._df.iloc[row_idx]
        text = _unwrap_response(row[self._resp_col[resolved]])
        cost = float(row[self._cost_col[resolved]])
        if cost != cost:  # NaN — RouterBench has gaps for some models
            cost = 0.0
        return BackendResult(
            text=text,
            model=resolved,
            prompt_tokens=estimate_tokens(prompt),
            completion_tokens=estimate_tokens(text),
            cost_usd=cost,
            tokens_estimated=True,
            replay_hit=True,
        )

    async def generate(self, model: str, messages: Sequence[ChatMessage]) -> BackendResult:
        # iloc + dict lookups are cheap, but keep the event loop clean anyway.
        return await asyncio.to_thread(self._lookup, model, prompt_text(messages))
