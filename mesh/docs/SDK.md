# Mesh LLM SDK Usage Guide

Python, Rust, Swift, Kotlin, and Node.js all offer an embedded node. Select
client-only, serve-only, or combined mode when constructing it. Client mode joins
a mesh and consumes inference without loading a serving runtime. Serve-only
mode loads and advertises local models but rejects SDK inference requests.
Combined mode does both.

Node.js also has a [client-only package](sdk/node.md), `@mesh-llm/sdk-client`.
It keeps the `Node` API for joining by invitation and calling remote models
while leaving the embedded host out of the native addon. Node.js is the
first packaging target. The path to the other four SDKs is to expose the
shared Rust client in each language and verify it against the same real
mesh peers. Until then, use their embedded client mode.

| SDK | Guide |
|---|---|
| Rust | [Rust](sdk/rust.md) |
| Python | [Python](sdk/python.md) |
| Swift | [Swift](sdk/swift.md) |
| Kotlin | [Kotlin](sdk/kotlin.md) |
| Node.js | [Node.js](sdk/node.md) |

**SDK breaking change:** the legacy thin `Client`, its in-memory keypair hex
constructor, and the Rust facade's `client`/`node` feature split have been removed.
Platform constructors accept an optional Mesh LLM owner keystore path. These constructor changes are
separate from the model-discovery API split below; mesh advertisement remains
compatible.

## Model discovery

All SDKs expose a native `node.models` catalog for every mesh-advertised workload,
including OCR and other non-LLM models. List filters, pagination, exact lookup
and per-provider observations have the same semantics across languages.
Compatibility inference model lists remain LLM-only. See
[Mesh model discovery](MODEL_DISCOVERY.md) for HTTP shapes and migration.

Native catalog queries do not use HTTP. Compatibility inference and some other
node operations still use the embedded listener; this is not a claim that the
entire SDK lifecycle is HTTP-free.

## Native Rust discovery and inference

Rust consumers can use `MeshNode::inference_models()` to discover local and remote models
with their advertised thinking effort levels, then pass the selected model's
provider-specific target and a `ChatCompletionRequest` to
`MeshNode::chat_completion()`. Startup readiness and discovery use native runtime
state. Built-in models run in process. For a plugin chat model, the selected provider
posts to the plugin's OpenAI-compatible HTTP endpoint. Peer requests reach
that provider over native QUIC. The provider applies admission policy before
dispatch and never retries on another provider.
See the [complete Rust example](sdk/rust.md) for joining a mesh, waiting for model
metadata, selecting an effort, and requesting inference.

Thinking metadata contains only model-specific effort strings. Missing metadata
is unknown, including older peers; render-probe observations are not guarantees
about generated reasoning. The legacy HTTP client and management status methods
remain available separately.

Thinking effort metadata is also exposed by Kotlin and Swift from
`listModels()` as `Model.thinkingEfforts`, by Node.js as
`model.metadata.thinking_efforts`, and by Python as
`Model.thinking_efforts`. The [Rust](sdk/rust.md), [Node.js](sdk/node.md),
[Kotlin](sdk/kotlin.md), [Swift](sdk/swift.md), and
[Python](sdk/python.md) guides show how to select an effort.

Native streaming deadlines are part of the protocol contract. A unary request
must finish within five minutes. A stream has no total-duration limit: it fails
after five minutes without progress, and a frame write blocked by flow control
times out after fifteen seconds. See the
[native chat protocol](design/message_protocol.md#native-chat-inference-0x0f).

## Common SDK capabilities

### Local runtime capacity

Rust, Node.js, Python, Swift, and Kotlin can read the latest published local
runtime capacity in process, without a console listener or an inference request.

For a plugin chat model, the host reads capacity from the endpoint's
`GET /v1/models` health probe at startup and about every 15 seconds.
The first positive `context_length` or `max_model_len` gives tokens per lane.
The first positive `max_concurrent_requests` or `parallel` gives the lane
count, which defaults to one. Without a context size, capacity is unknown.
You can read capacity before listing models. A registered built-in backend
takes precedence even when its capacity is unknown.

Use an exact local serving ID. Results contain execution lanes (including busy
lanes), the smallest per-lane context budget, the total context pool, and the
oldest observation's Unix timestamp in milliseconds. Each call reads shared
state again. Unknown or unsupported models, unavailable instances, or incomplete
observations return an absent value (`None`, `null`, or `nil`). A stopped node
returns an error. The timestamp can lag during long inference; the caller
chooses its freshness policy. Capacity observations do not reserve resources.
Retired instances are excluded; newly registered instances require an observation
before their model has complete capacity.

| SDK | Call | Unsigned fields |
|---|---|---|
| Rust | `node.runtime_capacity(model)?` | `usize` lanes, `u64` context and timestamp |
| Node.js | `await node.runtimeCapacity(model)` | `bigint` |
| Python | `await node.runtime_capacity(model)` | `int` |
| Swift | `try await node.runtimeCapacity(model)` | `UInt64` |
| Kotlin | `node.runtimeCapacity(model)` | `ULong` |

### Local runtime metrics

Query a running embedded node with the exact serving ID. The result holds one
observation per local instance with available data and can be empty. Poll the
SDK for updates, including while a model is idle. Use the KV pool and decode
timestamps to check each measurement's freshness independently.

| SDK | Read |
| --- | --- |
| Rust | `node.runtime_metrics(model)?` |
| Node.js | `await node.runtimeMetrics(model)` |
| Python | `await node.runtime_metrics(model)` |
| Swift | `try await node.runtimeMetrics(model)` |
| Kotlin | `node.runtimeMetrics(model)` |

The observations expose admitted and waiting requests and aggregate generated
text tokens per second. An unavailable gauge is absent. A measured idle rate
is zero. KV occupancy includes retained resident cells and is independent of
prompt reuse. This API reads local state in process.

### Shared operations

| Capability | Contract across Rust, Node.js, Python, Swift and Kotlin |
|---|---|
| Lifecycle | Start, stop, status and join by invite token in client, serve-only or combined mode |
| Native runtimes | Explicit install with progress, list, resolve/validate, remove/prune and version/ABI queries |
| Model catalog | Native list/get for every primary-mesh workload, AND filters, bounded pages and provider observations |
| Compatibility inference | LLM-only model list, lossless requests and SSE streams |
| Compatibility OCR | Binary upload, exact model ID, format/page options and preserved provider response information |
| Native inference tasks | Typed single-result inference, placement policy, cancellation, and structured task errors |
| Memberships | Add/list/remove additional isolated meshes while sharing already loaded models |
| Live transcription | Send PCM16 or float samples, commit turns, read events, stop/close |

OpenAI-compatible requests and compatibility OCR check HTTP success by default in every SDK.
For explicit provider-error handling, Rust exposes `request_raw`, `stream_raw`
and `document_ocr_raw`; the other SDKs accept `raiseForStatus: false` or Python's
`raise_for_status=False` where a raw response is requested. Raw responses retain
status, content type and body. Node.js raw responses expose `statusCode`,
`contentType`, `body` and `json()`; check `statusCode` explicitly in raw mode.
This aligns earlier raw-default Rust/Swift/Kotlin request behavior; callers that
inspect non-success responses must now opt into raw mode.

Live transcription uses `start_live_transcription` in Rust/Python and
`startLiveTranscription` in Node.js/Swift/Kotlin. Sessions support PCM16 and
floating point audio, explicit turn commit, individual events or event streams,
graceful stop returning remaining events, and immediate close. Defaults are
16 kHz mono audio and turn detection with threshold `0.5`, 300 ms prefix padding
and 500 ms silence. An explicit null turn detector (Python `None`) enables
push-to-talk. Events preserve speech-start/stop, delta, committed, completed and
error variants. Embedded sessions in all five SDKs communicate through typed
channels directly to a locally loaded speech model.
Remote-only speech models are rejected before audio is accepted. Rust's explicit
`LiveTranscription::start` and `OpenAiClient` retain network-based mesh relaying.
Sample rates remain 8000–96000 Hz, with the same language, prompt, model/profile,
VAD, cadence and tentative-result options. Dropping either native half, closing
the session, or stopping the node signals cancellation. Admission remains held
until the backend session ends. Native sessions validate audio rate, cadence and VAD settings before startup
returns; invalid options fail before audio is accepted.
Turn IDs remain opaque and stable within each session.

Native task inference supports embeddings, reranking, speech synthesis,
structured decisions, file transcription, OCR, image similarity, depth, and
image classification. Use local-only routing when inference must stay on the
current node. The default local-first policy can send your audio, documents,
or images to a peer when no compatible local provider is available. Local ONNX media
execution requires the `onnx-task-runtime` build feature and a target-specific
ONNX Runtime. The current prebuilt ONNX Runtime set lacks Mac Catalyst and
the Android `armeabi-v7a` and `x86_64` ABIs. Native local-first tasks on those
builds can use a compatible peer. Local ONNX execution on those targets also
needs a runtime built and packaged for the target.
The language guides show typed requests, results, and cancellation.

## In-memory node configuration

Rust applications can construct `MeshNodeConfig::new()` and edit the complete
typed Mesh configuration. Platform applications can build a native object and
pass it to `Node.fromConfig` in Swift, Kotlin, and Node.js, or
`Node.from_config` in Python. The constructors use the same native schema.

| Key | Settings |
| --- | --- |
| `mode` | `client`, `serve_only`, or `serve` (combined) |
| `http` | API and console ports, console UI |
| `serving` | Explicit model selection and VRAM limit |
| `network` | Join tokens, discovery, bind addresses, relays, and publication |
| `admission` | Owner key, trust, and mesh requirements |
| `storage` | State directory and optional file-backed config path |
| `log_format`, `startup_timeout` | Log format and a duration with `secs` and `nanos` |
| `mesh` | All Mesh settings, including `models` and the `plugin` array |

An empty object uses the Rust startup defaults, including combined mode.
`mesh` accepts the same keys as standard Mesh configuration. A plugin entry can
set its name, enablement, command, arguments, startup behavior, and nested
`settings`. Installed plugin schemas validate those settings at startup.
`storage.state_dir` selects a directory for durable application state.
Configuration and revisions stay in memory by default. Use
`storage.config_path` to select file-backed behavior. A node accepts one
configuration source.

## Native Runtime Artifacts

The accepted packaging direction is documented in
[design/NATIVE_RUNTIMES.md](https://github.com/Mesh-LLM/skippy/blob/main/docs/design/NATIVE_RUNTIMES.md). In short: native
runtimes are release artifacts, not implicit Cargo builds. Runtime selection
defaults to the running MeshLLM release manifest, but compatibility is enforced
against the exact Skippy ABI version supported by the loader.

Native runtime artifacts use this layout:

```text
meshllm-native-runtime-<platform>-<backend-lane>/
  manifest.json
  README.md
  lib/
    libllama.{dylib|so|dll}
    libggml*.{dylib|so|dll}
```

The manifest records the MeshLLM version, exact Skippy ABI, platform,
structured backend requirements, load-order library paths, release URL,
checksum, and optional signature metadata. Runtime compatibility is exact
Skippy ABI plus platform/backend requirements; MeshLLM version remains part of
cache layout and pruning.

Baseline artifact names:

| Artifact directory | Target | Backend lane |
|---|---|---|
| `meshllm-native-runtime-darwin-aarch64-metal` | `aarch64-apple-darwin` | Metal |
| `meshllm-native-runtime-darwin-aarch64-cpu` | `aarch64-apple-darwin` | CPU |
| `meshllm-native-runtime-linux-x86_64-cpu` | `x86_64-unknown-linux-gnu` | CPU |
| `meshllm-native-runtime-linux-x86_64-cuda12` | `x86_64-unknown-linux-gnu` | CUDA 12 |
| `meshllm-native-runtime-linux-x86_64-cuda13` | `x86_64-unknown-linux-gnu` | CUDA 13 |
| `meshllm-native-runtime-linux-x86_64-cuda13-sm120` | `x86_64-unknown-linux-gnu` | CUDA 13 Blackwell |
| `meshllm-native-runtime-linux-x86_64-vulkan` | `x86_64-unknown-linux-gnu` | Vulkan |
| `meshllm-native-runtime-linux-x86_64-rocm` | `x86_64-unknown-linux-gnu` | ROCm/HIP |
| `meshllm-native-runtime-windows-x86_64-cpu` | `x86_64-pc-windows-msvc` | CPU |
| `meshllm-native-runtime-windows-x86_64-cuda12` | `x86_64-pc-windows-msvc` | CUDA 12 |
| `meshllm-native-runtime-windows-x86_64-cuda13` | `x86_64-pc-windows-msvc` | CUDA 13 |
| `meshllm-native-runtime-windows-x86_64-vulkan` | `x86_64-pc-windows-msvc` | Vulkan |
| `meshllm-native-runtime-windows-x86_64-rocm` | `x86_64-pc-windows-msvc` | ROCm/HIP |

CUDA and ROCm compatibility is encoded as structured backend metadata, not as
free-form flavor matching. CUDA runtimes declare a toolkit major and optional
SM architectures; ROCm runtimes can declare GFX targets.

The packaging scripts live in [Skippy](https://github.com/Mesh-LLM/skippy), not in this Mesh checkout.
Run [`scripts/skippy-pin.sh`](../../scripts/skippy-pin.sh) from the Mesh checkout and check out the
commit it prints in Skippy. Build and package one flavor from that pinned checkout:

```bash
scripts/package-native-runtime.sh \
  --build \
  --backend cuda \
  --target x86_64-unknown-linux-gnu \
  --out dist/native-runtimes
```

For the CUDA 13 `sm120` lane, select a CUDA 13 `nvcc` (set `CUDACXX` to its path
if needed) and use `--backend cuda-blackwell`. The backend selects the architecture,
not the toolkit version. Mesh's
[`scripts/build-skippy-runtime.sh`](../../scripts/build-skippy-runtime.sh) also
invokes Skippy's packaging script from a pinned Skippy checkout.

Verify produced artifacts from the same Skippy checkout:

```bash
scripts/verify-native-runtime-package.sh dist/native-runtimes/*.tar.gz
```

## Selecting a Runtime

Cargo, npm, SwiftPM, and Maven dependencies provide language SDKs. Native
runtimes are resolved at install or application startup from release artifacts,
not built implicitly by the package manager.

Normal online install:

```bash
mesh-llm runtime install
```

Explicit backend policy examples:

```bash
mesh-llm runtime install cuda12
mesh-llm runtime install cuda13
mesh-llm runtime install exact:meshllm-native-runtime-linux-x86_64-cuda13-sm120
```

Offline or packaged install:

```bash
mesh-llm runtime install --bundle-dir path/to/meshllm-native-runtime-darwin-aarch64-metal
```

Rust SDK consumers can use the same resolver/downloader path directly:

```rust
use mesh_llm_sdk::native_runtime::{
    NativeRuntimeInstallOptions, RuntimeSelection, install_native_runtime,
};

let outcome = install_native_runtime(NativeRuntimeInstallOptions {
    selection: RuntimeSelection::Recommended,
    cache_dir: Some(app_cache_dir.join("skippy-native-runtimes")),
    bundle_dirs: vec![app_resources.join("meshllm-native-runtime")],
    progress: Some(std::sync::Arc::new(|event| {
        update_progress(event.downloaded_bytes, event.total_bytes);
    })),
    ..Default::default()
})
.await?;
```

Manifest discovery order:

1. explicit manifest path
2. explicit manifest URL
3. `MESH_LLM_NATIVE_RUNTIME_MANIFEST_URL`
4. GitHub release `native-runtimes.json` for the running MeshLLM version

Generated runtime crates are not the supported distribution story for native
runtimes in this PR. The supported path is release artifacts plus the release
manifest, shared by the CLI, SDK, and autoupdater.

For offline packages, set `MESH_LLM_NATIVE_RUNTIME_BUNDLE_DIR` at runtime to a
directory that holds the unpacked runtime, or pass that directory to the SDK
resolver in `bundle_dirs`.

## Validation

Check the Rust SDK, UniFFI bridge, Node.js addon, and the platform package tests
using their package-local test commands. A serve-only or combined node needs a
matching installed native runtime; see the installation guidance above.
