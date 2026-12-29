from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


class MeshError(RuntimeError):
    """Base exception raised by the Python SDK."""


class OpenAIRequestError(MeshError):
    def __init__(
        self,
        status_code: int | None,
        body: str | None,
        *,
        message: str | None = None,
    ) -> None:
        self.status_code = status_code
        self.body = body
        self.message = message
        detail = message or body or "OpenAI-compatible request failed"
        if status_code is None:
            super().__init__(detail)
        else:
            super().__init__(f"OpenAI-compatible request failed with HTTP {status_code}: {detail}")


@dataclass(frozen=True, slots=True)
class Model:
    id: str
    name: str
    context_length: int | None = None
    #: Reasoning effort levels the provider advertises for this serving ID.
    #: ``None`` means unknown (an older provider or an unprobed model); an empty
    #: tuple means the provider reports that this template has no effort levels.
    thinking_efforts: tuple[str, ...] | None = None


@dataclass(frozen=True, slots=True)
class MeshModelRuntime:
    """One serving runtime's observation of a provider's local replica.

    ``context_length`` is absent when the task runtime has no text limit.
    """

    model_name: str
    ready: bool
    identity_hash: str | None = None
    context_length: int | None = None


@dataclass(frozen=True, slots=True)
class MeshModelProvider:
    """Facts observed together for one provider and, for plugins, one endpoint.

    Runtime limits, capabilities, and thinking or channel requirements describe
    this provider only; another replica of the same model may differ. Values the
    SDK does not interpret are preserved as decoded JSON.
    """

    provider_id: str
    local: bool
    available: bool
    operations: tuple[str, ...]
    endpoint_id: str | None = None
    plugin: str | None = None
    workload_class: str | None = None
    capabilities: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None
    runtime: MeshModelRuntime | None = None
    thinking: Any = None
    requires: Any = None


@dataclass(frozen=True, slots=True)
class MeshModel:
    """One public serving identity, retaining each provider's own observations.

    ``kind``, ``availability``, and ``workload_class`` stay plain strings so an
    advertisement from a newer peer survives; unrecognized workloads arrive as
    ``"unknown"``.
    """

    id: str
    display_name: str
    kind: str
    availability: str
    operations: tuple[str, ...]
    providers: tuple[MeshModelProvider, ...]
    workload_class: str | None = None
    metadata: dict[str, Any] | None = None
    virtual_model: Any = None


@dataclass(frozen=True, slots=True)
class MeshModelPage:
    """One bounded discovery result; pass ``next_cursor`` back unchanged."""

    data: tuple[MeshModel, ...]
    next_cursor: str | None = None


@dataclass(frozen=True, slots=True)
class LaneCapacity:
    """Complete local capacity for one exact serving ID. This does not reserve lanes."""

    execution_lanes: int
    #: Smallest lane context, safe for any lane.
    context_tokens_per_lane: int
    #: Sum of lane contexts, not a per-request limit.
    context_pool_tokens: int
    #: Oldest observation in Unix milliseconds; the caller chooses its freshness policy.
    captured_at_unix_ms: int


@dataclass(frozen=True, slots=True)
class SharedKvPool:
    """Cell occupancy and capacity of one shared native attention pool."""

    used_cells: int
    total_cells: int
    captured_at_unix_ms: int


@dataclass(frozen=True, slots=True)
class CacheTier:
    """Usage and cumulative activity for one cache tier."""

    used_bytes: int | None
    budget_bytes: int
    hits: int
    misses: int
    bytes_read: int | None
    bytes_written: int | None


@dataclass(frozen=True, slots=True)
class RuntimeMetrics:
    """Latest gauges from one local serving instance."""

    instance_id: str
    captured_at_unix_ms: int
    shared_kv_pool: SharedKvPool | None
    active_requests: int | None
    waiting_requests: int | None
    decode_tokens_per_second: float | None
    decode_captured_at_unix_ms: int | None = None
    l2: CacheTier | None = None
    l3: CacheTier | None = None


@dataclass(frozen=True, slots=True)
class Status:
    running: bool
    mode: str
    api_base_url: str
    console_url: str
    payload: dict[str, Any] | None


@dataclass(frozen=True, slots=True)
class LiveTurnDetection:
    """Server-side turn detection settings."""

    threshold: float = 0.5
    prefix_padding_ms: int = 300
    silence_duration_ms: int = 500


@dataclass(frozen=True, slots=True)
class LiveTranscriptionOptions:
    """Options for a live session. Use ``turn_detection=None`` for manual commits."""

    model: str | None = None
    language: str | None = None
    prompt: str | None = None
    sample_rate: int = 16_000
    turn_detection: LiveTurnDetection | None = field(default_factory=LiveTurnDetection)
    step_ms: int | None = None
    tentative: bool = False


@dataclass(frozen=True, slots=True)
class LiveTranscriptionEvent:
    """A turn boundary, transcript update, completed transcript, or session error."""

    type: str
    item_id: str | None = None
    audio_start_ms: int | None = None
    audio_end_ms: int | None = None
    text: str | None = None
    transcript: str | None = None
    message: str | None = None


@dataclass(frozen=True, slots=True)
class OpenAIStreamStarted:
    request_id: str
    status_code: int
    content_type: str | None


@dataclass(frozen=True, slots=True)
class OpenAIStreamChunk:
    request_id: str
    event: str | None
    data: str
    raw: str

    @property
    def done(self) -> bool:
        return self.data == "[DONE]"

    def json(self) -> Any:
        if self.done:
            return None
        return json.loads(self.data)


OpenAIStreamEvent = OpenAIStreamStarted | OpenAIStreamChunk


@dataclass(frozen=True, slots=True)
class OpenAIResponse:
    status_code: int
    content_type: str | None
    body: str

    def json(self) -> dict[str, Any]:
        value = json.loads(self.body)
        if not isinstance(value, dict):
            raise MeshError("OpenAI-compatible response body was not a JSON object")
        return value
