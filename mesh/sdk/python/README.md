# MeshLLM Python SDK

The package exposes one real embedded `Node` with client, serve-only, and
combined roles. The legacy thin `Client` is removed. See the
[Python usage guide](../../docs/sdk/python.md) for current constructors,
streaming, role selection, and native runtime requirements.

The `serve` role serves local models; `combined` also permits mesh inference.
Client mode starts no native serving runtime. Supply a Mesh LLM owner keystore
path through `ownerKeyPath`/`owner_key_path` if owner identity is required.

## Configure a node in memory

Start with `Node.from_config()` or pass a mapping with native startup options
and a `mesh` section. It accepts the full Mesh configuration,
including models, worker counts, plugins, and nested plugin settings.
See the [in-memory configuration guide](../../docs/SDK.md#in-memory-node-configuration).

## Discover every advertised workload

`node.models` reads this node's primary mesh inventory in process, including
local and remote non-LLM models. `node.inference.list_models()` remains the
LLM-only compatibility list.

```python
page = await node.models.list()
ocr = await node.models.list(workload_class="document_ocr", available=True)
details = await node.models.get("org/model@revision#profile")
if page.next_cursor is not None:
    following = await node.models.list(cursor=page.next_cursor)
```

Filters combine with AND. Supplied filters are sent verbatim, so preserving them
while continuing a cursor keeps the page consistent; restart the list without a
cursor when the native snapshot expires. Unrecognized workloads arrive as
`"unknown"`, and `kind`/`availability`/`workload_class` stay plain strings so an
advertisement from a newer peer survives.

Results are `MeshModelPage`, `MeshModel`, and `MeshModelProvider` dataclasses.
Provider `capabilities`, `metadata`, `thinking`, and `requires` stay decoded
JSON: the SDK does not interpret them, and absent facts remain `None` rather
than defaults. `metadata` carries the runtime-reported facts, including
`artifact_format`, `operations`, `input_modalities`, and `output_modalities`
for ONNX task models.

## Local runtime capacity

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

## Live runtime metrics

```python
for sample in await node.runtime_metrics("exact-serving-id"):
    print(sample.shared_kv_pool, sample.active_requests,
          sample.waiting_requests, sample.decode_tokens_per_second,
          sample.decode_captured_at_unix_ms, sample.l2, sample.l3)
```

Each entry is a local instance. A missing gauge is `None`.

Optional `l2` and `l3` snapshots report cache usage and budget in bytes and
cumulative hits and misses. The disk tier also reports bytes read and written.
L3 is shared by local runtimes, so use one snapshot per node for disk totals.

## Component tests

From the repository root, use an existing Python 3.10 or newer interpreter:

```bash
python3 -I -B mesh/sdk/python/tests/test_client.py
```

This existing unittest runner adds only this component's source directory to
its import path. It tests the actual Python node lifecycle, cancellation and
stream behavior with local native-handle fixtures; no external Python test
packages, installed wheel, native build, model or endpoint are required for
these cases. Packaging separately uses the Hatchling build dependency declared
in `mesh/sdk/python/pyproject.toml`; building and publishing a wheel still requires
the matching native bridge.

This is an optional language-component command, separate from generic
`just ci-validate`. It does not replace or qualify the four locked ecosystem
clients, their required smoke/release or explicit embedding-workload cadence,
or real platform/model compatibility.

## Native bridge bindings

Generate bindings from the exact prebuilt Mesh FFI library using UniFFI 0.32.0.
The main repository supplies the matching UDL and crate metadata. The library
supplies the exported Rust metadata and API checksums; UDL-only generation
can produce incompatible checksums for Mesh's combined UDL/proc-macro surface.

```bash
mesh/sdk/python/scripts/generate-python-bindings.sh /absolute/uniffi-bindgen /absolute/libmeshllm_ffi.dylib
mesh/sdk/python/scripts/build-native.sh /absolute/libmeshllm_ffi.dylib
python3 -I -B mesh/sdk/python/tests/test_binding.py
```

Use the matching `.so` or `.dll` on other platforms. The SDK-owned lazy loader
checks every generated API checksum before caching the native module. Generated
UniFFI output is preserved apart from trailing whitespace normalization.
After regenerating bindings, update the matching file hash in `sdk-inputs.json`;
for `mesh_ffi.py`, use the SHA-256 of
`src/meshllm/_generated/mesh_ffi.py` for the
`files["src/meshllm/_generated/mesh_ffi.py"]` entry. The
`cargo xtool` command that verified this manifest was removed with
`tools/xtask`; nothing replaces it yet.
The component tests above use mock handles; the binding tests require the real
sibling bridge and test checksum refusal and native version readback without
starting services. Neither test suite qualifies model
serving or a published wheel.

The SDK's source distribution includes the native bridge prepared by
`scripts/build-native.sh`, so the default `python -m build` sdist-to-wheel flow
can build the platform wheel without compiling or downloading a bridge.

## Native inference tasks

Run typed inference with a running node and a model ID from native discovery.
The default routing prefers the local provider and can use a peer. Select
local-only routing to keep the request on the current node.

The request variants cover embeddings, reranking, speech synthesis,
structured decisions, file transcription, document OCR, image similarity,
depth estimation, and image classification. Local ONNX media tasks require
a native build with the `onnx-task-runtime` feature and compatible ONNX
Runtime libraries for its target platform.

```python
from meshllm import TaskRequest, TaskRouting, TaskUpload

# node is a running combined node with these workload models configured.
vectors = await node.run_task("embedder", TaskRequest.embed(["mesh inference"]),
                              routing=TaskRouting.LOCAL_ONLY)
print(vectors.embeddings[0])

pages = await node.run_task("ocr", TaskRequest.ocr(
    TaskUpload(pdf_bytes, "scan.pdf", "application/pdf"), pages="1-2"),
    routing=TaskRouting.LOCAL_ONLY)
print(pages.text)
```

Cancel the awaiting asyncio task to stop the native request. `TaskError`
exposes `kind`, `model`, and the provider's advertised `operations`.

## Live transcription

Use `node.start_live_transcription(LiveTranscriptionOptions(...))` with a
locally loaded speech model. Its in-process session accepts PCM audio, emits
transcript events, and supports explicit commits, stop, and close.
See the [live transcription example](../../docs/sdk/python.md#live-transcription).
