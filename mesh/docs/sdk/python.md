# Python SDK source ownership

The Python package, generated UniFFI bindings, component tests, locked dependency environments, and OpenAI/LiteLLM/LangChain/embedding clients live in [mesh/sdk/python](../../sdk/python/README.md). Mesh CI admits the component's checked-in source manifest before preparing its locked environments. It no longer restores a second SDK repository. Compatibility and embedding checks keep their existing cadence.

Generate bindings from the Mesh source in this checkout with an existing UniFFI 0.32.0 generator and an already built Mesh FFI library. Packaging consumes the supplied native library; it does not build a bridge implicitly. The wrapper and generated bindings must match the Mesh native API and runtime ABI.

# Python SDK

The Python package exposes one `Node` with `client`, `serve`, and `combined`
roles. `serve` is serve-only; inference methods reject that role.

```python
from meshllm import Node

async with Node.create(mode="client", auto_join=True) as node:
    models = await node.inference.list_models()
    response = await node.inference.chat_completions({
        "model": models[0].id,
        "messages": [{"role": "user", "content": "Hello"}],
    })
```

To join a mesh by token, use `join_tokens=(token,)` instead of `auto_join=True`.
To serve, use `mode="serve"` or `mode="combined"` and pass
`models=("publisher/model:quant",)`. Serving requires an installed matching
native runtime. Set `owner_key_path` to a Mesh LLM owner keystore path when
owner identity is required. The old in-memory keypair hex constructor and
`Client` class have been removed.

With a matching native bridge, `Node.from_config()` starts from SDK defaults.
Pass a mapping to configure startup options and the full `mesh` settings,
including models and plugins. See the
[in-memory configuration reference](../SDK.md#in-memory-node-configuration).

```python
async with Node.from_config({
    "mode": "client",
    "mesh": {"plugin": [{"name": "telemetry", "enabled": False}]},
}) as node:
    models = await node.inference.list_models()
```

Streaming is available through `node.inference.stream_chat_completions(...)`
and `stream_responses(...)`; each event carries the original SSE data and raw
frame. See [native runtime guidance](../SDK.md#native-runtime-artifacts).

Join tokens locate a mesh; private membership requires enforced
[admission control](../MESHES.md#ownership-and-admission-control).

## Local runtime capacity

For a plugin chat model, the host reads capacity from the endpoint's
`GET /v1/models` health probe at startup and about every 15 seconds.
The first positive `context_length` or `max_model_len` gives tokens per lane.
The first positive `max_concurrent_requests` or `parallel` gives the lane
count, which defaults to one. Without a context size, capacity is unknown.
You can read capacity before listing models. A registered built-in backend
takes precedence even when its capacity is unknown.

For a started serving node and an exact local serving ID:

```python
capacity = await node.runtime_capacity("exact-serving-id")
if capacity is not None:
    print(capacity.execution_lanes, capacity.context_tokens_per_lane,
          capacity.context_pool_tokens, capacity.captured_at_unix_ms)
```

`LaneCapacity` fields are unsigned 64-bit values preserved as Python `int`.
This reads the latest native observation, including busy lanes, without HTTP
or a reservation. Unknown, unsupported, unavailable or incomplete capacity
returns `None`; stopped nodes raise the native error. The timestamp is the
oldest observation in Unix milliseconds; callers choose the freshness policy.
The total pool is not a per-request context limit.

## Thinking effort levels

`list_models()` reports the reasoning effort levels each advertised model
accepts, so an application can select a supported level before requesting
inference:

```python
models = await node.inference.list_models()
model = next(
    model for model in models
    if model.thinking_efforts and "high" in model.thinking_efforts
)
response = await node.inference.chat_completions({
    "model": model.id,
    "messages": [{"role": "user", "content": "Explain lock ordering."}],
    "reasoning_effort": "high",
})
```

`thinking_efforts` is `None` when the provider advertises no effort metadata —
an older provider or a model the host has not probed — and an empty tuple when
the provider reports that the model's template exposes no effort levels. The
list comes from the node's model catalog, which merges the mesh providers
serving that ID.

## Discover every advertised workload

`node.models` queries the primary mesh inventory directly through the native
bridge, including local and remote non-LLM providers. Existing
`node.inference.list_models()` remains the LLM-only compatibility list.

```python
page = await node.models.list()
ocr = await node.models.list(workload_class="document_ocr", available=True)
details = await node.models.get("org/model@revision#profile")
if page.next_cursor is not None:
    following = await node.models.list(cursor=page.next_cursor)
```

Results are `MeshModelPage`, `MeshModel`, and `MeshModelProvider` dataclasses.
Filters combine with AND. Keep filters unchanged when continuing a page, and
restart if its snapshot expires. Missing metadata is unknown. Unrecognized
workloads become `unknown`; the original peer string is not preserved.
Each provider retains its runtime limits, capabilities
and optional thinking observations and plugin requirements. See
[Mesh model discovery](../MODEL_DISCOVERY.md) for complete HTTP and SDK shapes.

Use a Python SDK release and native bridge containing these APIs together.
The public wrapper and generated bindings are maintained in this repository;
publishing a new Python wheel remains a separate release step.

## Native inference tasks

Use `node.run_task` with a model ID from native discovery. The default routing
prefers a compatible local provider. Choose `TaskRouting.LOCAL_ONLY` to keep
execution on this node.

```python
from meshllm import TaskRequest, TaskRouting

response = await node.run_task("embedder", TaskRequest.embed(["mesh inference"]),
                               routing=TaskRouting.LOCAL_ONLY)
print(response.embeddings[:1])
```

Cancel the awaiting asyncio task to cancel the native request. `TaskError`
exposes `kind`, `model` when available, and `operations`.
See [examples for all nine tasks](../../docs-site/content/sdks/sdk-python.mdx#native-inference-tasks)
for request constructors and result fields.

## Invoke document OCR

```python
from meshllm import DocumentOcrOptions

response = await node.inference.document_ocr(
    pdf_bytes,
    DocumentOcrOptions(
        model="ocr-model",
        filename="scan.pdf",
        content_type="application/pdf",
        response_format="markdown",
        max_pages=2,
    ),
)
markdown = response.body
```

Document bytes are uploaded unchanged as multipart data. Files must be nonempty
and at most 64 MiB; `max_pages` must be positive when supplied. Formats are
`json`, `text`, or `markdown`. The response preserves `status_code`,
`content_type`, and `body`; use `.json()` for JSON output. Provider HTTP errors
raise `OpenAIRequestError` by default. Pass `raise_for_status=False` to inspect
the provider response directly.

## Native runtime management

Client mode needs no model-serving runtime. Serving applications explicitly
install or resolve one before starting the node. With application-owned
`app_cache_dir` and a bundled `runtime_bundle_dir`:

```python
from meshllm import (
    NativeRuntimeInstallOptions,
    current_mesh_version,
    current_skippy_abi_version,
    install_native_runtime,
    installed_native_runtimes,
    resolve_native_runtime,
    validate_native_runtime,
)

options = NativeRuntimeInstallOptions(
    mesh_version=current_mesh_version(),
    skippy_abi_version=current_skippy_abi_version(),
    cache_dir=str(app_cache_dir),
    bundle_dirs=(str(runtime_bundle_dir),),
    allow_download=False,
)
outcome = await install_native_runtime(options)
cached = await installed_native_runtimes(options.cache_dir)
resolved = await resolve_native_runtime(options)
validated = await validate_native_runtime(str(runtime_bundle_dir), options)
```

`install_native_runtime` can report `NativeRuntimeDownloadProgress` through its
`on_progress` callback. Online installs allow downloads when explicitly invoked
with `allow_download=True`; node startup never installs implicitly.
`resolve_native_runtime` defaults to `allow_download=False`, and validation
always disables downloads. Outcomes and runtime records are typed dataclasses.

`remove_native_runtime(mesh_version, native_runtime_id, cache_dir=...)` removes
a selected cached runtime. `prune_native_runtimes(cache_dir=...,
active_mesh_version=...)` defaults to `keep_active_and_previous`; `active_only`
is also supported. Runtime version/ABI queries use the matching native bridge.

## Additional memberships

```python
from meshllm import MeshMembershipConfig

team = await node.add_membership(MeshMembershipConfig(
    name="team",
    api_port=9338,
    join_tokens=(team_token,),
    trusted_owners=(team_owner,),
))
memberships = await node.memberships()
removed = await node.remove_membership("team")
```

Each membership has its own identity, allowlist, peers and API port and shares
the node's loaded models. `node.models` remains scoped to the primary mesh.

## Live transcription

Use a locally loaded speech model that advertises `live_transcription` in
native discovery. Audio and events pass through in-process native channels.

```python
from meshllm import LiveTranscriptionOptions

options = LiveTranscriptionOptions(
    model="speech-model", sample_rate=16000, turn_detection=None,
    step_ms=400, tentative=True,
)
async with await node.start_live_transcription(options) as session:
    await session.send_audio(pcm16_samples)
    await session.commit()
    event = await session.next_event()
    remaining_events = await session.stop()
```

Use signed 16-bit mono PCM for `send_audio`, or floating point samples for
`send_audio_f32`. Defaults use 16 kHz audio and server-side turn detection;
`turn_detection=None` ends a turn on explicit `commit`. `events()` provides an
async event iterator. `stop` finishes the session and returns its remaining
events. `close` abandons it. Context exit and cancelling an awaiting session
operation close the native session.

`step_ms` accepts 200 to 5000 ms; `None` keeps the node's 1000 ms default.
Shorter steps run more transcription passes. `tentative` defaults to `False`.

Confirmed deltas are append-only. Recognition errors in confirmed text cannot
be corrected by later passes or the completed event. Shorter transcription
intervals do not guarantee better recognition accuracy.

Native transcription failures end the session after an error event. Start a
new session to retry. Request-validation errors may leave the session open.

Each `tentative` event replaces the previous unconfirmed text for its `item_id`;
empty text clears it. Append `delta` text to the confirmed transcript and let
`completed` replace the whole turn, including tentative text. Read events
concurrently with microphone input.
