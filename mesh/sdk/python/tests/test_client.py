from __future__ import annotations

import asyncio
import json
import pathlib
import sys
import threading
import unittest
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))

from meshllm import (
    LaneCapacity,
    LiveTranscriptionEvent,
    LiveTranscriptionOptions,
    LiveTurnDetection,
    MeshModel,
    MeshModelPage,
    Node,
    OpenAIRequestError,
    OpenAIStreamChunk,
    OpenAIStreamStarted,
    TaskError,
    TaskErrorKind,
    TaskRequest,
    TaskRouting,
    TaskUpload,
)
from meshllm.client import _EventSink


_MESH_PROVIDER = {
    "provider_id": "node-a",
    "local": True,
    "endpoint_id": "primary",
    "workload_class": "document_ocr",
    "available": True,
    "operations": ["ocr"],
    "capabilities": {"vision": False},
    "metadata": {
        "workload_class": "document_ocr",
        "artifact_format": "onnx",
        "operations": ["ocr"],
        "input_modalities": ["image"],
        "output_modalities": ["text"],
    },
    "runtime": {"model_name": "ocr-model", "ready": True},
    "requires": {"channels": ["docs"]},
}

_MESH_MODEL = {
    "id": "org/model@revision#profile",
    "display_name": "OCR model",
    "kind": "model",
    "workload_class": "document_ocr",
    "availability": "available",
    "operations": ["ocr"],
    "metadata": {"artifact_format": "onnx"},
    "providers": [_MESH_PROVIDER],
    "virtual_model": None,
}


class FakeOpenAIStreamEvent:
    def __init__(self, kind: str, **values: object) -> None:
        self.kind = kind
        self.request_id = "stream-1"
        self.status_code = values.get("status_code")
        self.content_type = values.get("content_type")
        self.event_type = values.get("event_type")
        self.data = values.get("data")
        self.raw = values.get("raw")
        self.error = values.get("error")
        self.body = values.get("body")

    def is_started(self) -> bool:
        return self.kind == "started"

    def is_sse(self) -> bool:
        return self.kind == "sse"

    def is_completed(self) -> bool:
        return self.kind == "completed"

    def is_failed(self) -> bool:
        return self.kind == "failed"


class FakeHandle:
    def __init__(self) -> None:
        self.started = False
        self.cancelled: list[str] = []
        self.last_openai: tuple[str, dict[str, object]] | None = None
        self.last_model_query: dict[str, object] | None = None
        self.last_model_id: str | None = None

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.started = False

    def status(self) -> object:
        return SimpleNamespace(
            running=self.started,
            mode="client",
            api_base_url="http://127.0.0.1:9337/v1" if self.started else "",
            console_url="http://127.0.0.1:3131" if self.started else "",
            payload_json='{"peers":[]}' if self.started else "null",
        )

    def inference_list_models(self) -> list[object]:
        return [
            SimpleNamespace(
                id="model-a",
                name="Model A",
                context_length=131_072,
                thinking_efforts=["low", "high"],
            ),
            SimpleNamespace(
                id="model-b",
                name="Model B",
                context_length=None,
                thinking_efforts=None,
            ),
            SimpleNamespace(
                id="model-c",
                name="Model C",
                context_length=None,
                thinking_efforts=[],
            ),
        ]

    def openai_request(self, path: str, body_json: str) -> object:
        body = json.loads(body_json)
        self.last_openai = (path, body)
        if body.get("model") == "missing":
            return SimpleNamespace(status_code=404, content_type="application/json", body='{"error":"missing"}')
        response = {
            "choices": [{
                "message": {"tool_calls": body.get("tools", [])},
                "finish_reason": "tool_calls",
            }],
            "usage": {"total_tokens": 12},
        }
        return SimpleNamespace(status_code=200, content_type="application/json", body=json.dumps(response))

    def openai_stream(self, path: str, body_json: str, listener: object) -> str:
        body = json.loads(body_json)
        self.last_openai = (path, body)
        if body.get("model") == "missing":
            listener.on_event(
                FakeOpenAIStreamEvent(
                    "failed",
                    status_code=404,
                    error="model not found",
                    body='{"error":"missing"}',
                )
            )
            return "stream-1"
        listener.on_event(FakeOpenAIStreamEvent(
            "started", status_code=200, content_type="text/event-stream"
        ))
        tool_delta = {
            "choices": [{
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "function": {"arguments": '{"city":"Syd'},
                    }],
                },
            }],
        }
        data = json.dumps(tool_delta)
        listener.on_event(FakeOpenAIStreamEvent(
            "sse",
            event_type=(
                "response.function_call_arguments.delta"
                if path == "/v1/responses"
                else None
            ),
            data=data,
            raw=f"data: {data}\n\n",
        ))
        listener.on_event(FakeOpenAIStreamEvent("sse", data="[DONE]", raw="data: [DONE]\n\n"))
        listener.on_event(FakeOpenAIStreamEvent("completed"))
        return "stream-1"

    def cancel(self, request_id: str) -> None:
        self.cancelled.append(request_id)

    def mesh_models_json(self, query_json: str) -> str:
        query = json.loads(query_json)
        self.last_model_query = query
        if query.get("cursor") == "expired":
            raise RuntimeError("discovery snapshot expired")
        return json.dumps({
            "data": [_MESH_MODEL],
            "next_cursor": "page-2" if query.get("limit") else None,
        })

    def mesh_model_json(self, model_id: str) -> str:
        self.last_model_id = model_id
        if model_id != _MESH_MODEL["id"]:
            raise RuntimeError(f"unknown serving id {model_id}")
        return json.dumps(_MESH_MODEL)


class NodeTests(unittest.IsolatedAsyncioTestCase):
    async def test_event_sink_bounds_callbacks_before_the_event_loop(self) -> None:
        class RecordingLoop:
            def __init__(self) -> None:
                self.callbacks: list[Callable[[], None]] = []

            def call_soon_threadsafe(
                self, callback: Callable[[], None], *args: object
            ) -> None:
                if args:
                    raise AssertionError("unexpected callback arguments")
                self.callbacks.append(callback)

        loop = RecordingLoop()
        sink = _EventSink(cast(asyncio.AbstractEventLoop, loop))
        for _ in range(300):
            sink.on_event(FakeOpenAIStreamEvent("sse"))

        self.assertEqual(len(loop.callbacks), 1)
        loop.callbacks[0]()
        with self.assertRaisesRegex(RuntimeError, "consumer fell behind"):
            await sink.next()

    def test_from_config_forwards_defaults_and_nested_plugin_settings(self) -> None:
        handle = FakeHandle()
        calls: list[dict[str, object]] = []

        def create_config(encoded: str) -> FakeHandle:
            calls.append(json.loads(encoded))
            return handle

        config = {
            "mode": "client",
            "mesh": {
                "models": [{"model": "org/model:quant", "throughput": {"parallel": 2}}],
                "plugin": [{"name": "example", "settings": {"nested": {"enabled": True}}}],
            },
            "storage": {"state_dir": "/app/mesh"},
        }
        binding = SimpleNamespace(create_node_config_json=create_config)
        with patch("meshllm.client.native", return_value=binding):
            self.assertIs(Node.from_config()._handle, handle)
            self.assertIs(Node.from_config(config)._handle, handle)
        self.assertEqual(calls, [{}, config])

    async def test_create_embedded_roles(self) -> None:
        calls: list[tuple[object, ...]] = []
        handle = FakeHandle()
        binding = SimpleNamespace(create_node=lambda *args: (calls.append(args), handle)[1])
        with patch("meshllm.client.native", return_value=binding):
            for mode in ("client", "serve", "combined"):
                node = Node.create(mode=mode, models=("model-a",))
                self.assertIs(node._handle, handle)
        self.assertEqual([call[0] for call in calls], ["client", "serve", "combined"])
        self.assertTrue(all(call[2] == ["model-a"] for call in calls))

    async def test_lifecycle_and_models(self) -> None:
        handle = FakeHandle()
        client = Node(handle)

        async with client:
            self.assertTrue((await client.status()).running)
            models = await client.inference.list_models()
            self.assertEqual(models[0].id, "model-a")
            self.assertEqual(models[0].context_length, 131_072)

        self.assertFalse(handle.started)

    async def test_model_discovery_maps_every_workload_and_keeps_open_json(self) -> None:
        handle = FakeHandle()
        node = Node(handle)

        page = await node.models.list(limit=1)

        self.assertIsInstance(page, MeshModelPage)
        self.assertEqual(page.next_cursor, "page-2")
        model = page.data[0]
        self.assertIsInstance(model, MeshModel)
        self.assertEqual(model.id, "org/model@revision#profile")
        self.assertEqual(model.display_name, "OCR model")
        self.assertEqual(model.kind, "model")
        self.assertEqual(model.workload_class, "document_ocr")
        self.assertEqual(model.availability, "available")
        self.assertEqual(model.operations, ("ocr",))
        self.assertEqual(model.metadata, {"artifact_format": "onnx"})
        self.assertIsNone(model.virtual_model)
        provider = model.providers[0]
        self.assertEqual(provider.provider_id, "node-a")
        self.assertTrue(provider.local)
        self.assertTrue(provider.available)
        self.assertEqual(provider.endpoint_id, "primary")
        self.assertIsNone(provider.plugin)
        self.assertEqual(provider.workload_class, "document_ocr")
        self.assertEqual(provider.capabilities, {"vision": False})
        self.assertEqual(provider.metadata["artifact_format"], "onnx")
        self.assertEqual(provider.metadata["input_modalities"], ["image"])
        self.assertEqual(provider.requires, {"channels": ["docs"]})
        self.assertIsNone(provider.thinking)
        # An absent limit stays unknown rather than becoming zero.
        self.assertEqual(provider.runtime.model_name, "ocr-model")
        self.assertTrue(provider.runtime.ready)
        self.assertIsNone(provider.runtime.identity_hash)
        self.assertIsNone(provider.runtime.context_length)

    async def test_model_discovery_sends_only_supplied_filters_and_forwards_cursor(self) -> None:
        handle = FakeHandle()
        node = Node(handle)

        await node.models.list()
        self.assertEqual(handle.last_model_query, {})

        await node.models.list(workload_class="document_ocr", available=True, limit=1)
        self.assertEqual(
            handle.last_model_query,
            {"workload_class": "document_ocr", "available": True, "limit": 1},
        )

        page = await node.models.list(workload_class="document_ocr", cursor="page-2")
        self.assertEqual(
            handle.last_model_query,
            {"workload_class": "document_ocr", "cursor": "page-2"},
        )
        self.assertIsNone(page.next_cursor)

    async def test_model_discovery_get_forwards_the_exact_serving_id(self) -> None:
        handle = FakeHandle()
        node = Node(handle)

        model = await node.models.get("org/model@revision#profile")

        self.assertEqual(handle.last_model_id, "org/model@revision#profile")
        self.assertEqual(model.id, "org/model@revision#profile")

    async def test_model_discovery_surfaces_native_failures(self) -> None:
        node = Node(FakeHandle())

        with self.assertRaisesRegex(RuntimeError, "snapshot expired"):
            await node.models.list(cursor="expired")
        with self.assertRaisesRegex(RuntimeError, "unknown serving id"):
            await node.models.get("missing")

    async def test_runtime_capacity_forwards_exact_ids_unsigned_values_absence_and_errors(self) -> None:
        serving_id = "org/model@revision#profile"
        initial = SimpleNamespace(
            execution_lanes=2,
            context_tokens_per_lane=(1 << 63) - 1,
            context_pool_tokens=(1 << 64) - 2,
            captured_at_unix_ms=(1 << 64) - 1,
        )
        smaller = SimpleNamespace(
            execution_lanes=1,
            context_tokens_per_lane=4096,
            context_pool_tokens=4096,
            captured_at_unix_ms=123,
        )
        failure = RuntimeError("node is not running")
        current: object = initial
        requested: list[str] = []

        class CapacityHandle(FakeHandle):
            def runtime_capacity(self, model: str) -> object:
                requested.append(model)
                if current is failure:
                    raise failure
                return current

        node = Node(CapacityHandle())
        self.assertEqual(
            await node.runtime_capacity(serving_id),
            LaneCapacity(
                execution_lanes=2,
                context_tokens_per_lane=(1 << 63) - 1,
                context_pool_tokens=(1 << 64) - 2,
                captured_at_unix_ms=(1 << 64) - 1,
            ),
        )
        current = smaller
        capacity = await node.runtime_capacity(serving_id)
        self.assertIsInstance(capacity, LaneCapacity)
        self.assertEqual(
            (
                capacity.execution_lanes,
                capacity.context_tokens_per_lane,
                capacity.context_pool_tokens,
                capacity.captured_at_unix_ms,
            ),
            (1, 4096, 4096, 123),
        )
        current = None
        self.assertIsNone(await node.runtime_capacity(serving_id))
        current = failure
        with self.assertRaises(RuntimeError) as caught:
            await node.runtime_capacity(serving_id)
        self.assertIs(caught.exception, failure)
        self.assertEqual(requested, [serving_id] * 4)

    async def test_runtime_metrics_keeps_absent_gauges_distinct_from_idle(self) -> None:
        class MetricsHandle(FakeHandle):
            def runtime_metrics(self, model: str) -> list[SimpleNamespace]:
                if model != "exact-serving-id":
                    return []
                return [SimpleNamespace(
                    instance_id="instance", captured_at_unix_ms=123,
                    shared_kv_pool=None, active_requests=None, waiting_requests=0,
                    decode_tokens_per_second=0.0,
                    decode_captured_at_unix_ms=7, l2=None,
                    l3=SimpleNamespace(used_bytes=0, budget_bytes=4096, hits=0,
                                       misses=1, bytes_read=None, bytes_written=23),
                )]

        node = Node(MetricsHandle())
        sample, = await node.runtime_metrics("exact-serving-id")
        self.assertIsNone(sample.shared_kv_pool)
        self.assertIsNone(sample.l2)
        self.assertEqual(sample.l3.used_bytes, 0)
        self.assertEqual(sample.l3.bytes_written, 23)
        self.assertIsNone(sample.active_requests)
        self.assertEqual(sample.waiting_requests, 0)
        self.assertEqual(sample.decode_tokens_per_second, 0.0)
        self.assertEqual(sample.decode_captured_at_unix_ms, 7)
        self.assertEqual(await node.runtime_metrics("unknown"), [])

    async def test_startup_failure_does_not_stop_a_node_that_never_started(self) -> None:
        class FailedStartHandle(FakeHandle):
            def __init__(self) -> None:
                super().__init__()
                self.stop_called = False

            def start(self) -> None:
                raise RuntimeError("start failed")

            def stop(self) -> None:
                self.stop_called = True

        handle = FailedStartHandle()
        with self.assertRaisesRegex(RuntimeError, "start failed"):
            await Node(handle).start()

        self.assertFalse(handle.stop_called)

    async def test_list_models_keeps_effort_states_distinct(self) -> None:
        handle = FakeHandle()
        client = Node(handle)

        models = await client.inference.list_models()

        self.assertEqual(models[0].thinking_efforts, ("low", "high"))
        self.assertIsNone(models[1].thinking_efforts)
        self.assertEqual(models[2].thinking_efforts, ())

    async def test_agent_request_preserves_tools_and_full_response(self) -> None:
        handle = FakeHandle()
        client = Node(handle)
        tool = {"type": "function", "function": {"name": "search"}}

        result = await client.inference.chat_completions({
            "model": "model-a",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "find it"}]}],
            "tools": [tool],
            "response_format": {"type": "json_schema", "json_schema": {"name": "answer"}},
            "stream": True,
        })

        self.assertEqual(handle.last_openai[0], "/v1/chat/completions")
        self.assertEqual(handle.last_openai[1]["tools"], [tool])
        self.assertFalse(handle.last_openai[1]["stream"])
        self.assertEqual(result["choices"][0]["message"]["tool_calls"], [tool])
        self.assertEqual(result["usage"]["total_tokens"], 12)

    async def test_non_success_response_raises_typed_error(self) -> None:
        client = Node(FakeHandle())

        with self.assertRaises(OpenAIRequestError) as raised:
            await client.inference.chat_completions({"model": "missing", "messages": []})

        self.assertEqual(raised.exception.status_code, 404)

    async def test_agent_stream_preserves_tool_call_deltas_and_raw_sse(self) -> None:
        handle = FakeHandle()
        events = [
            event
            async for event in Node(handle).inference.stream_chat_completions({
                "model": "model-a",
                "messages": [{"role": "user", "content": "weather?"}],
                "tools": [{"type": "function", "function": {"name": "weather"}}],
            })
        ]

        self.assertIsInstance(events[0], OpenAIStreamStarted)
        self.assertIsInstance(events[1], OpenAIStreamChunk)
        self.assertEqual(
            events[1].json()["choices"][0]["delta"]["tool_calls"][0]["index"],
            0,
        )
        self.assertIn("data:", events[1].raw)
        self.assertTrue(events[2].done)
        self.assertTrue(handle.last_openai[1]["stream"])

    async def test_responses_stream_preserves_named_events(self) -> None:
        handle = FakeHandle()
        events = [
            event
            async for event in Node(handle).inference.stream_responses({
                "model": "model-a",
                "input": "weather?",
                "tools": [{"type": "function", "name": "weather"}],
            })
        ]

        self.assertEqual(handle.last_openai[0], "/v1/responses")
        self.assertEqual(events[1].event, "response.function_call_arguments.delta")

    async def test_stream_failure_raises_typed_error_with_http_context(self) -> None:
        stream = Node(FakeHandle()).inference.stream_chat_completions({
            "model": "missing",
            "messages": [],
        })

        with self.assertRaises(OpenAIRequestError) as raised:
            await anext(stream)

        self.assertEqual(raised.exception.status_code, 404)
        self.assertEqual(raised.exception.body, '{"error":"missing"}')

    async def test_closing_agent_stream_cancels_native_request(self) -> None:
        handle = FakeHandle()
        stream = Node(handle).inference.stream_chat_completions({
            "model": "model-a",
            "messages": [{"role": "user", "content": "weather?"}],
        })

        first = await anext(stream)
        self.assertIsInstance(first, OpenAIStreamStarted)
        await stream.aclose()

        self.assertEqual(handle.cancelled, ["stream-1"])

    async def test_repeated_cancellation_during_stream_startup_cancels_native_request(self) -> None:
        started = threading.Event()
        release = threading.Event()
        cancel_started = threading.Event()
        release_cancel = threading.Event()

        class SlowHandle(FakeHandle):
            def openai_stream(self, path: str, body_json: str, listener: object) -> str:
                started.set()
                release.wait(timeout=2)
                return "slow-stream"

            def cancel(self, request_id: str) -> None:
                cancel_started.set()
                release_cancel.wait(timeout=2)
                super().cancel(request_id)

        handle = SlowHandle()
        stream = Node(handle).inference.stream_chat_completions({"model": "model-a"})
        task = asyncio.create_task(anext(stream))
        await asyncio.to_thread(started.wait, 2)

        task.cancel()
        release.set()
        await asyncio.to_thread(cancel_started.wait, 2)
        task.cancel()
        release_cancel.set()
        with self.assertRaises(asyncio.CancelledError):
            await task

        self.assertEqual(handle.cancelled, ["slow-stream"])

    async def test_repeated_cancellation_during_node_start_stops_started_node(self) -> None:
        started = threading.Event()
        release_start = threading.Event()
        stop_started = threading.Event()
        release_stop = threading.Event()

        class SlowHandle(FakeHandle):
            def start(self) -> None:
                started.set()
                release_start.wait(timeout=2)
                self.started = True

            def stop(self) -> None:
                stop_started.set()
                release_stop.wait(timeout=2)
                self.started = False

        handle = SlowHandle()
        task = asyncio.create_task(Node(handle).start())
        await asyncio.to_thread(started.wait, 2)

        task.cancel()
        release_start.set()
        await asyncio.to_thread(stop_started.wait, 2)
        task.cancel()
        release_stop.set()
        with self.assertRaises(asyncio.CancelledError):
            await task

        self.assertFalse(handle.started)

    async def test_stream_queue_overflow_fails_and_cancels_native_request(self) -> None:
        class FastHandle(FakeHandle):
            def openai_stream(self, path: str, body_json: str, listener: object) -> str:
                for _ in range(300):
                    listener.on_event(FakeOpenAIStreamEvent("sse", data="{}", raw="data: {}\n\n"))
                return "fast-stream"

        handle = FastHandle()
        stream = Node(handle).inference.stream_chat_completions({"model": "model-a"})

        with self.assertRaisesRegex(RuntimeError, "consumer fell behind"):
            await anext(stream)

        self.assertEqual(handle.cancelled, ["fast-stream"])


class TaskInputTests(unittest.TestCase):
    def test_task_constructors_reject_a_single_string_instead_of_splitting_it(self) -> None:
        from meshllm import TaskError, TaskErrorKind, TaskRequest, TaskUpload

        requests = (
            lambda: TaskRequest.embed("abc"),
            lambda: TaskRequest.rerank("query", "abc"),
            lambda: TaskRequest.image_similarity(TaskUpload(b"image"), "abc"),
        )
        for request in requests:
            with self.assertRaises(TaskError) as caught:
                request()
            self.assertEqual(caught.exception.kind, TaskErrorKind.INVALID_REQUEST)


class LiveTranscriptionTests(unittest.IsolatedAsyncioTestCase):
    async def test_completed_sessions_release_their_reader_thread(self) -> None:
        for ending in ("eof", "stop"):
            with self.subTest(ending=ending):
                reading = asyncio.Event()
                ended = threading.Event()
                threads = []
                loop = asyncio.get_running_loop()

                def next_event() -> None:
                    threads.append(threading.current_thread())
                    loop.call_soon_threadsafe(reading.set)
                    self.assertTrue(ended.wait(timeout=10))

                def stop() -> str:
                    threads.append(threading.current_thread())
                    ended.set()
                    return json.dumps([{"type": "completed", "transcript": "hello"}])

                native = SimpleNamespace(
                    next_event_json=next_event, stop_json=stop, close_audio=ended.set,
                )
                session = await Node(SimpleNamespace(start_live_transcription_json=lambda _: native)).start_live_transcription()
                reader = asyncio.create_task(session.next_event())
                try:
                    await asyncio.wait_for(reading.wait(), 10)
                    if ending == "stop":
                        results = await session.stop()
                        self.assertEqual(results[0].transcript, "hello")
                    else:
                        ended.set()
                    self.assertIsNone(await asyncio.wait_for(reader, 10))
                    for thread in threads:
                        await asyncio.to_thread(thread.join, 10)
                        self.assertFalse(thread.is_alive())
                    self.assertIsNone(await session.next_event())
                finally:
                    await session.close()

    async def test_options_audio_and_events_use_the_native_session(self) -> None:
        calls = []
        events = iter([
            {"type": "speech_started", "item_id": "turn", "audio_start_ms": 0},
            {"type": "tentative", "item_id": "turn", "text": ""},
            {"type": "delta", "item_id": "turn", "text": "hello"},
        ])

        def start(payload: str) -> SimpleNamespace:
            calls.append(("start", json.loads(payload)))
            return SimpleNamespace(
                send_audio=lambda samples: calls.append(("audio", samples)),
                send_audio_f32=lambda samples: calls.append(("float_audio", samples)),
                commit=lambda: calls.append(("commit",)),
                next_event_json=lambda: json.dumps(next(events)),
                stop_json=lambda: json.dumps([
                    {"type": "speech_stopped", "item_id": "turn", "audio_end_ms": 100},
                    {"type": "committed", "item_id": "turn"},
                    {"type": "completed", "item_id": "turn", "transcript": "hello"},
                    {"type": "error", "message": "fixture message"},
                ]),
                close_audio=lambda: calls.append(("close",)),
            )

        node = Node(SimpleNamespace(start_live_transcription_json=start))
        options = LiveTranscriptionOptions(
            model="whisper", language="en", prompt="Names", sample_rate=48_000,
            turn_detection=None, step_ms=400, tentative=True,
        )
        async with await node.start_live_transcription(options) as session:
            await session.send_audio((1, -2))
            await session.send_audio_f32((0.5, -0.5))
            await session.commit()
            self.assertEqual(await session.next_event(), LiveTranscriptionEvent(
                "speech_started", item_id="turn", audio_start_ms=0,
            ))
            self.assertEqual((await session.next_event()).text, "")
            self.assertEqual((await session.next_event()).text, "hello")
            stopped, committed, completed, error = await session.stop()
            self.assertEqual(stopped.audio_end_ms, 100)
            self.assertEqual(committed.type, "committed")
            self.assertEqual(completed.transcript, "hello")
            self.assertEqual(error.message, "fixture message")
        await session.close()

        self.assertEqual(calls, [
            ("start", {
                "model": "whisper", "language": "en", "prompt": "Names", "sample_rate": 48_000,
                "turn_detection": None, "step_ms": 400, "tentative": True,
            }),
            ("audio", [1, -2]), ("float_audio", [0.5, -0.5]), ("commit",), ("close",),
        ])

    async def test_iterator_close_and_defaults(self) -> None:
        closed = threading.Event()

        def start(payload: str) -> SimpleNamespace:
            self.assertEqual(json.loads(payload)["turn_detection"], {
                "threshold": 0.5, "prefix_padding_ms": 300, "silence_duration_ms": 500,
            })
            return SimpleNamespace(
                next_event_json=lambda: '{"type":"delta","item_id":"turn","text":"hello"}',
                close_audio=closed.set,
            )

        node = Node(SimpleNamespace(start_live_transcription_json=start))
        self.assertEqual(LiveTranscriptionOptions().turn_detection, LiveTurnDetection())
        for read_first in (False, True):
            with self.subTest(read_first=read_first):
                closed.clear()
                session = await node.start_live_transcription()
                events = session.events()
                if read_first:
                    self.assertEqual((await anext(events)).text, "hello")
                await events.aclose()
                self.assertTrue(closed.is_set())
                with self.assertRaises(StopAsyncIteration):
                    await anext(events)

    async def test_command_cancellation_does_not_wait_for_the_default_executor(self) -> None:
        from meshllm import LiveTranscription

        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        busy = asyncio.Event()
        release_default = threading.Event()

        def unrelated_work() -> None:
            loop.call_soon_threadsafe(busy.set)
            release_default.wait(timeout=10)

        unrelated = loop.run_in_executor(None, unrelated_work)
        try:
            await asyncio.wait_for(busy.wait(), 2)
            for method, args in (
                ("send_audio", ([1],)), ("send_audio_f32", ([0.5],)),
                ("commit", ()), ("stop", ()),
            ):
                with self.subTest(method=method):
                    entered = asyncio.Event()
                    closed = threading.Event()
                    completed = threading.Event()

                    def command(*_args: object) -> str:
                        loop.call_soon_threadsafe(entered.set)
                        if not closed.wait(timeout=10):
                            raise TimeoutError("session did not close")
                        completed.set()
                        return "[]"

                    session = LiveTranscription(SimpleNamespace(
                        send_audio=command, send_audio_f32=command, commit=command,
                        stop_json=command, close_audio=closed.set,
                    ))
                    task = asyncio.create_task(getattr(session, method)(*args))
                    try:
                        await asyncio.wait_for(entered.wait(), 2)
                        task.cancel()
                        done, _ = await asyncio.wait({task}, timeout=2)
                        self.assertIn(task, done)
                        with self.assertRaises(asyncio.CancelledError):
                            await task
                        self.assertTrue(completed.is_set())
                        self.assertFalse(release_default.is_set())
                    finally:
                        await session.close()
                        await asyncio.gather(task, return_exceptions=True)
        finally:
            release_default.set()
            await unrelated

    async def test_iterator_close_waits_for_a_pending_read_to_finish(self) -> None:
        from meshllm import LiveTranscription

        loop = asyncio.get_running_loop()
        reading = asyncio.Event()
        closed = threading.Event()

        def read() -> None:
            loop.call_soon_threadsafe(reading.set)
            if not closed.wait(timeout=10):
                raise TimeoutError("session did not close")

        session = LiveTranscription(SimpleNamespace(
            next_event_json=read, close_audio=closed.set,
        ))
        events = session.events()
        reader = asyncio.create_task(anext(events))
        try:
            await asyncio.wait_for(reading.wait(), 2)
            await asyncio.wait_for(events.aclose(), 2)
            self.assertTrue(closed.is_set())
            with self.assertRaises(StopAsyncIteration):
                await reader
        finally:
            await session.close()
            await asyncio.gather(reader, return_exceptions=True)

    async def test_repeated_cancellation_during_start_closes_the_returned_session(self) -> None:
        entered = threading.Event()
        release_start = threading.Event()
        closing = threading.Event()
        release_close = threading.Event()
        closed = threading.Event()

        def start(_payload: str) -> SimpleNamespace:
            entered.set()
            self.assertTrue(release_start.wait(timeout=10))
            return SimpleNamespace(close_audio=close)

        def close() -> None:
            closing.set()
            self.assertTrue(release_close.wait(timeout=10))
            closed.set()

        node = Node(SimpleNamespace(start_live_transcription_json=start))
        task = asyncio.create_task(node.start_live_transcription())
        try:
            self.assertTrue(await asyncio.to_thread(entered.wait, 10))
            task.cancel()
            release_start.set()
            self.assertTrue(await asyncio.to_thread(closing.wait, 10))
            task.cancel()
            self.assertFalse(task.done())
        finally:
            release_start.set()
            release_close.set()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(closed.is_set())

    async def test_live_reader_leaves_the_single_default_worker_free_to_commit(self) -> None:
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        entered = asyncio.Event()
        committed = threading.Event()

        def next_event() -> str:
            loop.call_soon_threadsafe(entered.set)
            if not committed.wait(timeout=5):
                raise TimeoutError("audio never committed")
            return '{"type":"delta","item_id":"turn","text":"hello"}'

        from meshllm import LiveTranscription

        session = LiveTranscription(SimpleNamespace(
            next_event_json=next_event, commit=committed.set, close_audio=committed.set,
        ))
        reader = asyncio.create_task(session.next_event())
        try:
            await asyncio.wait_for(entered.wait(), 2)
            await asyncio.wait_for(session.commit(), 2)
            event = await asyncio.wait_for(reader, 2)
            self.assertEqual(event.text, "hello")
        finally:
            await session.close()
            await asyncio.gather(reader, return_exceptions=True)

    async def test_cancelled_reader_closes_with_the_default_executor_busy(self) -> None:
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        reading = asyncio.Event()
        closed = threading.Event()
        finished = threading.Event()

        def next_event() -> None:
            loop.call_soon_threadsafe(reading.set)
            self.assertTrue(closed.wait(timeout=10))
            finished.set()

        native = SimpleNamespace(next_event_json=next_event, close_audio=closed.set)
        node = Node(SimpleNamespace(start_live_transcription_json=lambda _: native))
        session = await node.start_live_transcription()
        reader = asyncio.create_task(session.next_event())
        try:
            await asyncio.wait_for(reading.wait(), 10)
            reader.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(reader, 10)
            self.assertTrue(finished.is_set())
        finally:
            closed.set()


class NativeTaskTests(unittest.IsolatedAsyncioTestCase):
    async def test_ocr_forwards_binary_fields_and_routing(self) -> None:
        async def run(model, request, routing, cancellation):
            self.assertEqual(model, "ocr-model")
            self.assertEqual(routing, "local-only")
            self.assertEqual(request["document"], (b"PDF", "scan.pdf", "application/pdf"))
            self.assertEqual(request["pages"], "2-4")
            self.assertIsNone(request["max_pages"])
            return SimpleNamespace(text="report")

        binding = SimpleNamespace(
            TaskCancellationNative=object,
            TaskRoutingNative=SimpleNamespace(LOCAL_ONLY="local-only"),
            TaskRequestNative=SimpleNamespace(OCR=dict),
            TaskUploadNative=lambda *, bytes, filename, content_type: (bytes, filename, content_type),
        )
        with patch("meshllm.tasks.native", return_value=binding):
            result = await Node(SimpleNamespace(run_task_native=run)).run_task(
                "ocr-model", TaskRequest.ocr(TaskUpload(b"PDF", "scan.pdf", "application/pdf"), pages="2-4"),
                routing=TaskRouting.LOCAL_ONLY,
            )
        self.assertEqual(result.text, "report")

    async def test_cancel_signals_native_operation(self) -> None:
        started = asyncio.Event()
        stopped = asyncio.Event()

        async def run(*args):
            started.set()
            await asyncio.Future()

        binding = SimpleNamespace(
            TaskCancellationNative=lambda: SimpleNamespace(cancel=stopped.set),
            TaskRoutingNative=SimpleNamespace(LOCAL_FIRST="local-first"),
            TaskRequestNative=SimpleNamespace(EMBED=dict),
        )
        with patch("meshllm.tasks.native", return_value=binding):
            task = asyncio.create_task(Node(SimpleNamespace(run_task_native=run)).run_task(
                "model", TaskRequest.embed(["query"]),
            ))
            await asyncio.wait_for(started.wait(), 2)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertTrue(stopped.is_set())

    async def test_error_retains_kind_and_provider_operations(self) -> None:
        class NativeFailure(Exception):
            kind = SimpleNamespace(name="UNSUPPORTED")
            model = "model"
            operations = ["ocr"]
            detail = "no embedding operation"

        async def run(*args):
            raise NativeFailure()

        binding = SimpleNamespace(
            TaskCancellationNative=object,
            TaskRoutingNative=SimpleNamespace(LOCAL_FIRST="local-first"),
            TaskRequestNative=SimpleNamespace(EMBED=dict),
            TaskErrorNative=SimpleNamespace(Failed=NativeFailure),
        )
        with patch("meshllm.tasks.native", return_value=binding), self.assertRaises(TaskError) as context:
            await Node(SimpleNamespace(run_task_native=run)).run_task("model", TaskRequest.embed(["query"]))
        self.assertEqual(context.exception.kind, TaskErrorKind.UNSUPPORTED)
        self.assertEqual(context.exception.model, "model")
        self.assertEqual(context.exception.operations, ("ocr",))


if __name__ == "__main__":
    unittest.main()
