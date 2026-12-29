# Rust SDK

## Read local runtime capacity

For a plugin chat model, the host reads capacity from the endpoint's
`GET /v1/models` health probe at startup and about every 15 seconds.
The first positive `context_length` or `max_model_len` gives tokens per lane.
The first positive `max_concurrent_requests` or `parallel` gives the lane
count, which defaults to one. Without a context size, capacity is unknown.
You can read capacity before listing models. A registered built-in backend
takes precedence even when its capacity is unknown.

For a started serving node and an exact local serving ID:

```rust,no_run
use mesh_llm_sdk::{MeshNode, capacity::LaneCapacity};

fn capacity(node: &MeshNode, model: &str) -> anyhow::Result<Option<LaneCapacity>> {
    node.runtime_capacity(model)
}
```

The result reports `execution_lanes`, `context_tokens_per_lane`,
`context_pool_tokens`, and `captured_at_unix_ms`. Each call reads the latest
published native observation without HTTP. Busy lanes count toward capacity;
this does not reserve resources. `None` means unknown, unsupported, unavailable,
or incomplete capacity. Stopped nodes return an error. The timestamp is the
oldest observation; callers choose a freshness policy for long-running inference.

`mesh-llm-sdk` exposes one embedded `MeshNode`. Choose its role with the builder:

| Builder | Consumes mesh inference | Serves local models |
|---|---:|---:|
| `.client()` | yes | no |
| `.serve_only()` | no | yes |
| `.serve()` | yes | yes |

```toml
[dependencies]
mesh-llm-sdk = { version = "0.81.0" }
```

Native discovery returns one entry per provider and serving ID. Its
`thinking_efforts` advertises only model-specific effort strings, preserving
unknown (`None`) separately from an observed empty list.

Built-in models run in process. For a plugin chat model, the selected provider
posts to the plugin's OpenAI-compatible HTTP endpoint. Peer requests reach
that provider over native QUIC. The provider applies admission policy before
dispatch and never retries on another provider.

```rust,no_run
use mesh_llm_sdk::{MeshNode, inference::{
    ChatCompletionRequest, ChatMessage, MessageContent, ReasoningEffort,
}};

async fn example(invite_token: String) -> anyhow::Result<()> {
    let node = MeshNode::builder()
        .client()
        .join_token(invite_token)
        .start()
        .await?;
    let model = tokio::time::timeout(std::time::Duration::from_secs(30), async {
        loop {
            if let Some(model) = node.inference_models().await?.into_iter().find(|model| {
                model.thinking_efforts.as_ref().is_some_and(|efforts| {
                    efforts.iter().any(|effort| effort == "high")
                })
            }) {
                break Ok::<_, anyhow::Error>(model);
            }
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        }
    }).await??;
    let response = node.chat_completion(model.target, ChatCompletionRequest {
        messages: vec![ChatMessage {
            role: "user".into(),
            content: Some(MessageContent::Text("Explain lock ordering.".into())),
            extra: Default::default(),
        }],
        reasoning_effort: Some(ReasoningEffort::High),
        max_tokens: Some(512),
        ..Default::default()
    }).await?;
    println!("{response}");
    node.shutdown().await?;
    Ok(())
}
```

Discovery is asynchronous; the example waits for a suitable advertisement.
Use `.auto_join_public_mesh()` instead of `.join_token(token)` for a public mesh.
For combined serving/client use, select `.serve()` and add
`.model("publisher/model:quant")`. Serving needs a compatible installed native
runtime; see [runtime artifacts](../SDK.md#native-runtime-artifacts).

The selected target preserves its provider identity. Controls are validated
against the current load before execution; there is no silent fallback to a
provider with different thinking levels. Missing thinking metadata is unknown,
not disabled. Advertised values are render-only observations, not a guarantee
that generation obeys them.

For native streaming, call `chat_completion_stream(target, request).await?`
and read deltas with `stream.next_chunk().await`. Provider and effort errors may
arrive when reading chunks. Dropping the stream cancels inference; node shutdown
is reported as an error on a retained stream. Native remote inference cannot
consume a provider that requires payment. Older peers that do not implement
native inference return an error, with no HTTP fallback.

Local native backend failures preserve `mesh_llm_sdk::inference::InferenceError` in the
`anyhow::Error` chain. Use `downcast_ref::<InferenceError>()` and its `body()` or
`status()` to distinguish context exhaustion, invalid requests and retryable
backend failures without parsing display text. Remote failures retain the peer's
error message; they do not carry a local backend error type. Node.js, Swift and
Kotlin expose the structured fields of request and stream failures through
`details`, preserving status and raw bodies through their existing native bridges.
There is no native ABI or wire change. Python parity is deferred to a separate
change in its external SDK repository.

Backend-specific request options are retained in `ChatCompletionRequest::extra`.
For a local llama-compatible provider, `id_slot` selects a lane, `cache_prompt`
controls prompt reuse, and `chat_template_kwargs` preserves `enable_thinking` and
`preserve_thinking`. These are explicit extensions, not aliases for
`reasoning_effort`; bind them to the selected provider and check its support.
Image content parts, tool definitions/results and usage options use the existing
typed request fields. Native transport does not rename or discard extensions.

Streaming deadlines bound progress, not total duration: `chat_completion()` must
finish within five minutes, while `chat_completion_stream()` fails only after
five minutes without a chunk, so a generation that keeps producing is never cut
off. The provider applies the same inactivity window to its local backend. A
single frame write blocked by flow control, and the provider's read of the
request frame, time out after fifteen seconds.


## Discover every advertised workload

`node.models()` reads the primary mesh inventory directly in process, including
local and remote non-LLM models. `openai_client()?.models()` remains the LLM-only
compatibility list.

```rust,no_run
use mesh_llm_sdk::models::{MeshModelQuery, ModelWorkloadClass};
# async fn example(node: &mesh_llm_sdk::MeshNode) -> anyhow::Result<()> {
let page = node.models().list(MeshModelQuery::default()).await?;
let ocr = node.models().list(MeshModelQuery {
    workload_class: Some(ModelWorkloadClass::DocumentOcr),
    available: Some(true),
    ..Default::default()
}).await?;
let details = node.models().get("org/model@revision#profile").await?;
if let Some(cursor) = page.next_cursor {
    let following = node.models().list(MeshModelQuery {
        cursor: Some(cursor),
        ..Default::default()
    }).await?;
    let _ = following;
}
let _ = (ocr, details);
# Ok(())
# }
```

Filters combine with AND. Pages contain `data` and `next_cursor`; keep filters
unchanged when continuing and restart when a snapshot cursor expires. Model
metadata and provider observations are typed. A provider's runtime context limit
or thinking controls do not describe every replica. Missing metadata remains
unknown. See [Mesh model discovery](../MODEL_DISCOVERY.md) for complete shapes.

## Run a task on this node only

`run_task` prefers a compatible local model and can select a peer. Use
`TaskRouting::LocalOnly` to keep a typed task on the embedded node. Start the
node with `MeshNode::builder().serve()` to load a model and enable SDK inference.

```rust,no_run
use mesh_llm_sdk::{MeshNode, task::{TaskError, TaskRequest, TaskResponse, TaskRouting}};

async fn embed_here(node: &MeshNode, model: &str) -> Result<Vec<Vec<f32>>, TaskError> {
    let request = TaskRequest::Embed { input: vec!["text to embed".into()] };
    let response = node.run_task_with_routing(model, request, TaskRouting::LocalOnly).await?;
    let TaskResponse::Embed { embeddings, .. } = response else {
        return Err(TaskError::backend("expected embeddings"));
    };
    Ok(embeddings)
}
```

Local models configured for on-demand loading are eligible. If this node
cannot run the requested operation, lookup returns `TaskErrorKind::ModelUnavailable`
with the local model's advertised operations when available. Local-only ONNX
media requests, including OCR, return `TaskErrorKind::Unsupported` in builds
without `onnx-task-runtime`. Runtime and request failures retain their typed errors. `run_task_with_routing_cancellable` also takes
a future that resolves when the caller cancels the request.

See [examples for all nine tasks](../../docs-site/content/sdks/sdk-rust.mdx#run-a-task-on-this-node-only)
for request variants and result handling.

## Invoke document OCR

Upload bytes to a model discovered with the `DocumentOcr` workload:

```rust,no_run
use mesh_llm_sdk::documents::DocumentOcrOptions;
# async fn example(node: &mesh_llm_sdk::MeshNode, pdf: Vec<u8>) -> anyhow::Result<()> {
let mut options = DocumentOcrOptions::new("ocr-model");
options.filename = "scan.pdf".into();
options.content_type = "application/pdf".into();
options.response_format = Some("markdown".into());
let response = node.openai_client()?.document_ocr(pdf, options).await?;
// The default method rejects provider HTTP errors.
if response.status_code == 200 {
    let markdown = response.body;
    let _ = markdown;
}
# Ok(())
# }
```

Uploads must be nonempty and at most 64 MiB. `max_pages`, when supplied, must be
positive. Output formats are `json`, `text` and `markdown`. Validation/transport
failures and provider HTTP errors are errors. Use `document_ocr_raw` for
application status handling; it preserves provider status, content type and body.

`OpenAiClient::request` and `OpenAiClient::stream` preserve complete
OpenAI-compatible request bodies, including tools and response-format fields,
and reject non-success provider responses by default. For deliberate status
handling, use `request_raw` or `stream_raw`; `document_ocr_raw` provides the same
choice for multipart OCR. `OpenAiRequestError` retains `status_code`,
`content_type` and `body`. A serve-only node rejects `openai_client()` at the
SDK boundary.

## Build a node configuration in Rust

Start with `MeshNodeConfig::new()` and set the options your app needs. Use
`mesh_mut()` for direct access to the complete `MeshConfig`, `edit_mesh()` for
the model and plugin editors, and `into_builder()` for node startup options
such as the role, ports, owner key, and invite tokens.

```rust
use mesh_llm_sdk::MeshNodeConfig;

let mut config = MeshNodeConfig::new();
config.mesh_mut().gpu.parallel = Some(2);
config.edit_mesh(|mesh| {
    mesh.disable_plugin("telemetry")?;
    mesh.upsert_external_plugin("ocr", "/app/bin/mesh-ocr", ["--stdio"])?;
    Ok(())
})?;

let node = config
    .into_builder()
    .serve()
    .model("Qwen/Qwen3-8B-GGUF:Q4_K_M")
    .start()
    .await?;
```

Configuration and owner-control revisions live in memory. The app supplies the
desired configuration again on restart. Use `.state_dir(...)` to choose the
base directory for application state such as the logging store. The regular builder's
`.config_path(...)` starts a node with file-backed Mesh configuration. A file
that does not exist yet is read as an empty config, so a new profile can start
without one. A typo in the path does the same: the node then uses the built-in
relays unless the builder names others.

Installed plugin settings go through the plugin manifest's schema when the
node starts. Use `mesh.upsert_plugin(name)?.set_setting(key, value)` to assign
a setting. `mesh_llm_sdk::config` exports the typed Mesh settings and editors.

### Import bundled TOML defaults

An app can bundle startup defaults as a string and edit the typed Mesh settings
before startup. `MeshNodeConfig` accepts the standard Mesh tables plus an
optional `[sdk]` table. For example, `app.mesh.toml` can contain:

```toml
version = 1

[sdk]
mode = "serve"
api_port = 9347
console_port = 3141
startup_timeout_secs = 60
auto_join = false
publish = false

[[models]]
model = "Qwen/Qwen3-8B-GGUF:Q4_K_M"

[models.model_fit]
ctx_size = 8192
```

```rust
use mesh_llm_sdk::MeshNodeConfig;

let node = MeshNodeConfig::from_toml(include_str!("app.mesh.toml"))?
    .into_builder()
    .start()
    .await?;
```

`mode` accepts `client`, `serve_only`, or `serve`. Omitted SDK options use the
builder defaults. Builder calls such as `.api_port(...)` override values in
`[sdk]`. Use `mesh_mut()` before `into_builder()` to edit models and other Mesh
settings. Pass owner keys and invite tokens through the builder.

**Migration:** The old `MeshClient` re-export and `node` feature are removed from
this facade. Migrate callers to `MeshNode`; the embedded node owns mesh join,
local HTTP routing, and shutdown. This changes the SDK API but not mesh wire
protocols.

Previously unchecked Rust `request`/`stream` callers that inspect provider HTTP
errors must migrate to `request_raw`/`stream_raw`. The checked default now
matches the other language SDKs; raw responses remain explicitly available.
The temporary local-only `thinking_controls` API is replaced by `models()`
metadata and native `chat_completion()`.

## Live transcription

The node must have a local speech model loaded. Embedded transcription uses
typed in-process audio/event channels; remote-only models fail at startup.
Closing a session, dropping either native half, or shutting down the node
cancels the backend. Explicit Rust network sessions remain available through
`LiveTranscription::start` when mesh relaying is needed.

```rust,no_run
use mesh_llm_sdk::live_transcription::LiveTranscriptionOptions;
# async fn example(node: &mesh_llm_sdk::MeshNode, pcm16_samples: &[i16]) -> anyhow::Result<()> {
let mut session = node.start_live_transcription(LiveTranscriptionOptions {
    model: Some("speech-model".into()),
    sample_rate: 16_000,
    turn_detection: None,
    step_ms: Some(400),
    tentative: true,
    ..Default::default()
}).await?;
session.send_audio(pcm16_samples).await?;
session.commit().await?;
if let Some(event) = session.next_event().await {
    println!("{event:?}");
}
let remaining_events = session.stop().await?;
println!("{remaining_events:?}");
# Ok(())
# }
```

Supply signed 16-bit mono samples, or use `send_audio_f32` for float samples.
`step_ms` accepts 200 to 5000 ms; `None` keeps the node's 1000 ms default.
Shorter steps run more transcription passes. `tentative` defaults to `false`.

Confirmed deltas are append-only. Recognition errors in confirmed text cannot
be corrected by later passes or the completed event. Shorter transcription
intervals do not guarantee better recognition accuracy.

Native transcription failures end the session after an error event. Start a
new session to retry. Request-validation errors may leave the session open.

Each `Tentative` event replaces the previous unconfirmed text for its `item_id`;
empty text clears it. Append `Delta` text to the confirmed transcript and let
`Completed` replace the whole turn, including tentative text. Read events
concurrently with microphone input. `stop()` consumes the session and returns
unread events; dropping the session on error closes its transport.
