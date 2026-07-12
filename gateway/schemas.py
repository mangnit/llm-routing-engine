"""OpenAI-compatible request/response schemas for ``/v1/chat/completions``.

Only the fields the gateway acts on are modeled; unknown fields are accepted
and ignored (``extra="allow"``) so real OpenAI clients work unmodified.
Message content is modeled as a plain string — the list-of-parts (multimodal)
content form is out of scope for this project.
"""

from __future__ import annotations

import time
import uuid
from typing import Literal, Sequence

from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    n: int | None = None
    stop: str | list[str] | None = None
    stream: bool = False
    user: str | None = None

    def sampling_params(self) -> dict[str, object]:
        """The generation-affecting params that must participate in the exact-cache key."""
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "n": self.n,
            "stop": self.stop,
        }


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class Choice(BaseModel):
    index: int = 0
    message: ChatMessage
    finish_reason: str = "stop"


class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[Choice]
    usage: Usage


class DeltaMessage(BaseModel):
    role: str | None = None
    content: str | None = None


class ChunkChoice(BaseModel):
    index: int = 0
    delta: DeltaMessage
    finish_reason: str | None = None


class ChatCompletionChunk(BaseModel):
    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int
    model: str
    choices: list[ChunkChoice]


def prompt_text(messages: Sequence[ChatMessage]) -> str:
    """Canonical prompt text used by both cache layers and the replay lookup.

    Contents are joined without role prefixes so a single-user-message request
    reduces to the raw prompt string — exactly what RouterBench's ``prompt``
    column holds.
    """
    return "\n\n".join(m.content for m in messages)


def new_completion_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex[:24]}"


def build_response(text: str, model: str, prompt_tokens: int, completion_tokens: int) -> ChatCompletionResponse:
    """Assemble an OpenAI-shaped response for a fresh or cached completion."""
    return ChatCompletionResponse(
        id=new_completion_id(),
        created=int(time.time()),
        model=model,
        choices=[Choice(message=ChatMessage(role="assistant", content=text))],
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )
