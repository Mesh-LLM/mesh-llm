from __future__ import annotations

import asyncio
import json
from collections import deque
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from threading import Lock
from typing import TYPE_CHECKING, Any, TypeVar

from ._binding import native
from .tasks import TaskRequest, TaskRouting, _run_task
from .types import (
    CacheTier,
    LaneCapacity,
    LiveTranscriptionEvent,
    LiveTranscriptionOptions,
    MeshError,
    MeshModel,
    MeshModelPage,
    MeshModelProvider,
    MeshModelRuntime,
    Model,
    OpenAIRequestError,
    OpenAIResponse,
    OpenAIStreamChunk,
    OpenAIStreamEvent,
    OpenAIStreamStarted,
    RuntimeMetrics,
    SharedKvPool,
    Status,
)

if TYPE_CHECKING:
    from ._generated.mesh_ffi import CacheTierNative
    from .tasks import TaskResponse

_MAX_STREAM_EVENTS = 256
_NO_EVENT = object()
_TaskResult = TypeVar("_TaskResult")
# Closing must remain possible when the default executor is busy with native reads.
_LIVE_CLOSE_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mesh-live-close")


def _cache_tier(value: CacheTierNative | None) -> CacheTier | None:
    if value is None:
        return None
    return CacheTier(
        used_bytes=value.used_bytes,
        budget_bytes=value.budget_bytes,
        hits=value.hits,
        misses=value.misses,
        bytes_read=value.bytes_read,
        bytes_written=value.bytes_written,
    )


async def _await_owned_task(task: asyncio.Future[_TaskResult]) -> _TaskResult:
    """Keep waiting for owned cleanup even when the caller cancels repeatedly."""
    while True:
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if task.done():
                return task.result()


async def _cancel_stream_after_start(task: asyncio.Task[str], handle: Any) -> None:
    try:
        request_id = await task
    except asyncio.CancelledError:
        return
    except Exception:
        return
    await asyncio.to_thread(handle.cancel, request_id)


async def _stop_node_after_start(task: asyncio.Task[None], handle: Any) -> None:
    try:
        await task
    except asyncio.CancelledError:
        return
    except Exception:
        return
    await asyncio.to_thread(handle.stop)


async def _close_live_after_start(task: asyncio.Task[object]) -> None:
    try:
        handle = await task
    except asyncio.CancelledError:
        return
    except Exception:
        return
    await LiveTranscription(handle).close()


def _live_event_from_json(value: Any) -> LiveTranscriptionEvent:
    if not isinstance(value, dict) or not isinstance(value.get("type"), str):
        raise MeshError("invalid live transcription event")
    return LiveTranscriptionEvent(
        type=value["type"],
        item_id=value.get("item_id"),
        audio_start_ms=value.get("audio_start_ms"),
        audio_end_ms=value.get("audio_end_ms"),
        text=value.get("text"),
        transcript=value.get("transcript"),
        message=value.get("message"),
    )


def _model_from_native(model: object) -> Model:
    """Map one native catalog entry to the SDK record.

    ``thinking_efforts`` keeps three distinct states from the provider: a list of
    advertised levels, an empty tuple for a template that exposes none, and
    ``None`` when the provider did not advertise effort metadata at all.
    """
    efforts = getattr(model, "thinking_efforts", None)
    return Model(
        id=model.id,
        name=model.name,
        context_length=getattr(model, "context_length", None),
        thinking_efforts=None if efforts is None else tuple(efforts),
    )


def _json_object(value: object) -> dict[str, Any] | None:
    """Keep an open-ended JSON object as decoded, or ``None`` when absent."""
    return value if isinstance(value, dict) else None


def _mesh_model_runtime_from_json(value: object) -> MeshModelRuntime | None:
    if not isinstance(value, dict):
        return None
    return MeshModelRuntime(
        model_name=value["model_name"],
        ready=bool(value["ready"]),
        identity_hash=value.get("identity_hash"),
        context_length=value.get("context_length"),
    )


def _mesh_model_provider_from_json(value: Mapping[str, Any]) -> MeshModelProvider:
    return MeshModelProvider(
        provider_id=value["provider_id"],
        local=bool(value["local"]),
        available=bool(value["available"]),
        operations=tuple(value.get("operations") or ()),
        endpoint_id=value.get("endpoint_id"),
        plugin=value.get("plugin"),
        workload_class=value.get("workload_class"),
        capabilities=_json_object(value.get("capabilities")),
        metadata=_json_object(value.get("metadata")),
        runtime=_mesh_model_runtime_from_json(value.get("runtime")),
        thinking=value.get("thinking"),
        requires=value.get("requires"),
    )


def _mesh_model_from_json(value: Mapping[str, Any]) -> MeshModel:
    return MeshModel(
        id=value["id"],
        display_name=value["display_name"],
        kind=value["kind"],
        availability=value["availability"],
        operations=tuple(value.get("operations") or ()),
        providers=tuple(
            _mesh_model_provider_from_json(provider)
            for provider in value.get("providers") or ()
        ),
        workload_class=value.get("workload_class"),
        metadata=_json_object(value.get("metadata")),
        virtual_model=value.get("virtual_model"),
    )


def _mesh_model_page_from_json(value: Mapping[str, Any]) -> MeshModelPage:
    return MeshModelPage(
        data=tuple(_mesh_model_from_json(model) for model in value["data"]),
        next_cursor=value.get("next_cursor"),
    )


class _EventSink:
    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self._pending: deque[object] = deque()
        self._lock = Lock()
        self._available = asyncio.Event()
        self._notification_scheduled = False
        self._overflowed = False

    def on_event(self, event: object) -> None:
        with self._lock:
            if self._overflowed:
                return
            if len(self._pending) == _MAX_STREAM_EVENTS:
                self._pending.clear()
                self._pending.append(
                    RuntimeError(
                        f"OpenAI stream consumer fell behind by {_MAX_STREAM_EVENTS} events"
                    )
                )
                self._overflowed = True
            else:
                self._pending.append(event)
            if self._notification_scheduled:
                return
            self._notification_scheduled = True

        try:
            self._loop.call_soon_threadsafe(self._notify)
        except RuntimeError:
            with self._lock:
                self._notification_scheduled = False

    def _notify(self) -> None:
        self._available.set()

    async def next(self) -> object:
        while True:
            with self._lock:
                event = self._pending.popleft() if self._pending else _NO_EVENT
                if event is _NO_EVENT:
                    self._notification_scheduled = False
            if event is not _NO_EVENT:
                if isinstance(event, BaseException):
                    raise event
                return event

            self._available.clear()
            with self._lock:
                if self._pending:
                    self._available.set()
                    continue
            await self._available.wait()


class Models:
    """Complete advertised inventory of this node's primary mesh, read in process.

    Unlike :meth:`Inference.list_models`, which keeps the LLM-only compatibility
    list, this includes local and remote non-LLM models such as OCR, speech,
    embedding, similarity, and depth workloads.
    """

    def __init__(self, handle: object) -> None:
        self._handle = handle

    async def list(
        self,
        *,
        workload_class: str | None = None,
        kind: str | None = None,
        available: bool | None = None,
        limit: int | None = None,
        cursor: str | None = None,
    ) -> MeshModelPage:
        """List advertised workloads; supplied filters combine with AND.

        Preserve the filters while continuing a page with ``cursor``. Restart the
        list without a cursor when the snapshot expires.
        """
        query = {
            name: value
            for name, value in (
                ("workload_class", workload_class),
                ("kind", kind),
                ("available", available),
                ("limit", limit),
                ("cursor", cursor),
            )
            if value is not None
        }
        payload = await asyncio.to_thread(
            self._handle.mesh_models_json, json.dumps(query)
        )
        return _mesh_model_page_from_json(json.loads(payload))

    async def get(self, model_id: str) -> MeshModel:
        """Look up one exact public serving ID, including its profiles."""
        payload = await asyncio.to_thread(self._handle.mesh_model_json, model_id)
        return _mesh_model_from_json(json.loads(payload))


class Inference:
    """OpenAI-compatible inference through a running embedded node."""

    def __init__(self, handle: object) -> None:
        self._handle = handle

    async def list_models(self) -> list[Model]:
        models = await asyncio.to_thread(self._handle.inference_list_models)
        return [_model_from_native(model) for model in models]

    async def request(
        self,
        path: str,
        body: Mapping[str, Any],
        *,
        raise_for_status: bool = True,
    ) -> OpenAIResponse:
        """Send a lossless OpenAI-compatible request through the mesh.

        The body is serialized as-is, so agent fields such as ``tools``,
        ``tool_choice``, multimodal content blocks, ``response_format``, usage,
        and future protocol additions are not narrowed by the SDK.
        """
        response = await asyncio.to_thread(
            self._handle.openai_request,
            path,
            json.dumps(dict(body), separators=(",", ":")),
        )
        result = OpenAIResponse(
            status_code=response.status_code,
            content_type=response.content_type,
            body=response.body,
        )
        if raise_for_status and not 200 <= result.status_code < 300:
            raise OpenAIRequestError(result.status_code, result.body)
        return result

    async def chat_completions(self, body: Mapping[str, Any]) -> dict[str, Any]:
        request = dict(body)
        request["stream"] = False
        return (await self.request("/v1/chat/completions", request)).json()

    async def responses(self, body: Mapping[str, Any]) -> dict[str, Any]:
        request = dict(body)
        request["stream"] = False
        return (await self.request("/v1/responses", request)).json()

    async def stream(
        self, path: str, body: Mapping[str, Any]
    ) -> AsyncIterator[OpenAIStreamEvent]:
        """Stream complete OpenAI-compatible SSE events through the mesh.

        Each SSE payload remains unprojected. Text, reasoning, tool-call
        arguments, usage, provider extensions, and future event types are all
        available through :class:`OpenAIStreamChunk`.
        """
        request = dict(body)
        request["stream"] = True
        loop = asyncio.get_running_loop()
        sink = _EventSink(loop)
        start_task = asyncio.create_task(
            asyncio.to_thread(
                self._handle.openai_stream,
                path,
                json.dumps(request, separators=(",", ":")),
                sink,
            )
        )
        try:
            request_id = await asyncio.shield(start_task)
        except asyncio.CancelledError:
            cleanup_task = asyncio.create_task(
                _cancel_stream_after_start(start_task, self._handle)
            )
            await _await_owned_task(cleanup_task)
            raise
        finished = False
        try:
            while True:
                event = await sink.next()
                if event.is_started():
                    yield OpenAIStreamStarted(
                        request_id=event.request_id,
                        status_code=event.status_code,
                        content_type=event.content_type,
                    )
                elif event.is_sse():
                    yield OpenAIStreamChunk(
                        request_id=event.request_id,
                        event=event.event_type,
                        data=event.data,
                        raw=event.raw,
                    )
                elif event.is_completed():
                    finished = True
                    return
                elif event.is_failed():
                    finished = True
                    raise OpenAIRequestError(
                        event.status_code,
                        event.body,
                        message=event.error,
                    )
        finally:
            if not finished:
                await asyncio.to_thread(self._handle.cancel, request_id)

    async def stream_chat_completions(
        self, body: Mapping[str, Any]
    ) -> AsyncIterator[OpenAIStreamEvent]:
        stream = self.stream("/v1/chat/completions", body)
        try:
            async for event in stream:
                yield event
        finally:
            await stream.aclose()

    async def stream_responses(
        self, body: Mapping[str, Any]
    ) -> AsyncIterator[OpenAIStreamEvent]:
        stream = self.stream("/v1/responses", body)
        try:
            async for event in stream:
                yield event
        finally:
            await stream.aclose()


class _LiveTranscriptionEvents:
    def __init__(self, session: LiveTranscription) -> None:
        self._session = session
        self._events = session._events()
        self._read_lock = asyncio.Lock()

    def __aiter__(self) -> _LiveTranscriptionEvents:
        return self

    async def __anext__(self) -> LiveTranscriptionEvent:
        async with self._read_lock:
            return await anext(self._events)

    async def aclose(self) -> None:
        try:
            await self._session.close()
        finally:
            async with self._read_lock:
                await self._events.aclose()


class LiveTranscription:
    """Send audio and read events concurrently. Stop or close to end the session."""

    def __init__(self, handle: Any) -> None:
        self._handle = handle
        self._close_task: asyncio.Future[None] | None = None
        self._finished = False
        # A blocked read must leave the caller's executor free to send audio.
        self._read_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mesh-live-read")
        self._command_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mesh-live-command")

    async def _cancel_call(self, call: asyncio.Future[object]) -> None:
        await self.close()
        try:
            await call
        except Exception:
            # Closing can make the pending native operation report an error.
            # The cancelling caller receives CancelledError instead.
            pass

    async def _call(
        self, operation: Callable[..., _TaskResult], *args: object, read: bool = False,
    ) -> _TaskResult:
        if self._close_task is not None or self._finished:
            raise MeshError("live transcription session is closed")
        executor = self._read_executor if read else self._command_executor
        call = asyncio.get_running_loop().run_in_executor(executor, operation, *args)
        try:
            return await asyncio.shield(call)
        except asyncio.CancelledError:
            cleanup = asyncio.create_task(self._cancel_call(call))
            await _await_owned_task(cleanup)
            raise

    async def send_audio(self, samples: Sequence[int]) -> None:
        """Send signed 16-bit mono PCM at the configured sample rate."""
        await self._call(self._handle.send_audio, list(samples))

    async def send_audio_f32(self, samples: Sequence[float]) -> None:
        """Send mono floating-point PCM. The native SDK clips samples to [-1, 1]."""
        await self._call(self._handle.send_audio_f32, list(samples))

    async def commit(self) -> None:
        """End the current turn and leave its events available to read."""
        await self._call(self._handle.commit)

    async def next_event(self) -> LiveTranscriptionEvent | None:
        """Read the next event, or return None once the session and queue end."""
        if self._close_task is not None or self._finished:
            return None
        payload = await self._call(self._handle.next_event_json, read=True)
        if payload is None:
            self._finish_reads()
        return None if payload is None else _live_event_from_json(json.loads(payload))

    def _finish_reads(self) -> None:
        self._finished = True
        self._read_executor.shutdown(wait=False)
        self._command_executor.shutdown(wait=False)

    def events(self) -> _LiveTranscriptionEvents:
        """Yield session events. Closing the iterator also closes the session."""
        return _LiveTranscriptionEvents(self)

    async def _events(self) -> AsyncGenerator[LiveTranscriptionEvent]:
        try:
            while (event := await self.next_event()) is not None:
                yield event
        finally:
            await self.close()

    async def stop(self) -> list[LiveTranscriptionEvent]:
        """Finish transcription and collect events the reader has not consumed."""
        if self._finished:
            return []
        payload = json.loads(await self._call(self._handle.stop_json))
        if not isinstance(payload, list):
            raise MeshError("invalid live transcription event list")
        events = [_live_event_from_json(event) for event in payload]
        self._finish_reads()
        return events

    async def close(self) -> None:
        """Abandon the session without waiting for a transcript."""
        if self._close_task is None:
            self._close_task = asyncio.get_running_loop().run_in_executor(
                _LIVE_CLOSE_EXECUTOR, self._handle.close_audio,
            )
        try:
            await asyncio.shield(self._close_task)
        except asyncio.CancelledError:
            await _await_owned_task(self._close_task)
            raise
        finally:
            if self._close_task.done():
                self._read_executor.shutdown(wait=False)
                self._command_executor.shutdown(wait=False)

    async def __aenter__(self) -> LiveTranscription:
        return self

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        await self.close()


class Node:
    """An embedded mesh node in client, serve, or combined mode."""

    def __init__(self, handle: object) -> None:
        self._handle = handle
        self.inference = Inference(handle)
        self.models = Models(handle)

    @classmethod
    def from_config(cls, config: Mapping[str, Any] | None = None) -> Node:
        """Construct a node with native startup options and in-memory Mesh settings.

        Pass models, plugins and other Mesh settings in the mesh mapping.
        Set storage.state_dir to select the base directory for application state.
        """
        encoded = json.dumps(
            {} if config is None else dict(config),
            separators=(",", ":"),
            allow_nan=False,
        )
        return cls(native().create_node_config_json(encoded))

    @classmethod
    def create(
        cls,
        *,
        mode: str = "client",
        join_tokens: tuple[str, ...] = (),
        models: tuple[str, ...] = (),
        auto_join: bool = False,
        owner_key_path: str | None = None,
        api_port: int = 9337,
        console_port: int = 3131,
    ) -> Node:
        handle = native().create_node(
            mode,
            list(join_tokens),
            list(models),
            auto_join,
            owner_key_path,
            api_port,
            console_port,
        )
        return cls(handle)

    async def start(self) -> None:
        start_task = asyncio.create_task(asyncio.to_thread(self._handle.start))
        try:
            await asyncio.shield(start_task)
        except asyncio.CancelledError:
            cleanup_task = asyncio.create_task(
                _stop_node_after_start(start_task, self._handle)
            )
            await _await_owned_task(cleanup_task)
            raise

    async def run_task(
        self, model: str, request: TaskRequest, *, routing: TaskRouting = TaskRouting.LOCAL_FIRST,
    ) -> TaskResponse:
        """Run an in-process task. Cancelling the coroutine cancels the request."""
        return await _run_task(self._handle, model, request, routing)

    async def start_live_transcription(
        self, options: LiveTranscriptionOptions = LiveTranscriptionOptions(),
    ) -> LiveTranscription:
        """Start an in-process session with a locally loaded speech model."""
        payload = json.dumps(asdict(options), allow_nan=False)
        start = asyncio.create_task(
            asyncio.to_thread(self._handle.start_live_transcription_json, payload)
        )
        try:
            return LiveTranscription(await asyncio.shield(start))
        except asyncio.CancelledError:
            cleanup = asyncio.create_task(_close_live_after_start(start))
            await _await_owned_task(cleanup)
            raise

    async def stop(self) -> None:
        await asyncio.to_thread(self._handle.stop)

    async def status(self) -> Status:
        value = await asyncio.to_thread(self._handle.status)
        return Status(
            running=value.running,
            mode=value.mode,
            api_base_url=value.api_base_url,
            console_url=value.console_url,
            payload=json.loads(value.payload_json),
        )

    async def join_token(self, token: str) -> None:
        await asyncio.to_thread(self._handle.join_token, token)

    async def runtime_capacity(self, model: str) -> LaneCapacity | None:
        """Latest local capacity for an exact serving ID; ``None`` when unavailable.

        Raises the native error when the node is stopped.
        """
        value = await asyncio.to_thread(self._handle.runtime_capacity, model)
        if value is None:
            return None
        return LaneCapacity(
            execution_lanes=value.execution_lanes,
            context_tokens_per_lane=value.context_tokens_per_lane,
            context_pool_tokens=value.context_pool_tokens,
            captured_at_unix_ms=value.captured_at_unix_ms,
        )

    async def runtime_metrics(self, model: str) -> list[RuntimeMetrics]:
        """Latest local observations for every instance of an exact serving ID."""
        values = await asyncio.to_thread(self._handle.runtime_metrics, model)
        observations = []
        for value in values:
            pool = value.shared_kv_pool
            observations.append(RuntimeMetrics(
                instance_id=value.instance_id,
                captured_at_unix_ms=value.captured_at_unix_ms,
                shared_kv_pool=SharedKvPool(pool.used_cells, pool.total_cells, pool.captured_at_unix_ms)
                if pool is not None else None,
                active_requests=value.active_requests,
                waiting_requests=value.waiting_requests,
                decode_tokens_per_second=value.decode_tokens_per_second,
                decode_captured_at_unix_ms=value.decode_captured_at_unix_ms,
                l2=_cache_tier(value.l2),
                l3=_cache_tier(value.l3),
            ))
        return observations

    async def __aenter__(self) -> Node:
        await self.start()
        return self

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        await self.stop()
