# MeshLLM Kotlin SDK

The package exposes one real embedded `Node` with client, serve-only, and
combined roles. The legacy thin `Client` is removed. See the
[kotlin usage guide](../../docs/sdk/kotlin.md) for current constructors,
streaming, role selection, and native runtime requirements.

The `serve` role serves local models; `combined` also permits mesh inference.
Client mode starts no native serving runtime. Supply a Mesh LLM owner keystore
path through `ownerKeyPath`/`owner_key_path` if owner identity is required.

Discover every workload advertised in the node's mesh through the native API:

```kotlin
val page = node.models.list()
val ocr = node.models.list(MeshModelQuery(workloadClass = "document_ocr", available = true))
val model = node.models.get("org/model@revision#profile")
page.nextCursor?.let { cursor ->
    val next = node.models.list(MeshModelQuery(cursor = cursor))
}
```

Results use typed model, provider, runtime and page objects. Retain the same
filters when continuing a page. Unrecognized peer workloads become `unknown`;
the original peer string is not preserved; optional metadata remains absent
when unknown. Open-ended capabilities,
thinking, channel requirements and plugin metadata uses `JsonElement`. Runtime observations
apply to their provider. `inference.listModels()` remains the LLM-only
compatibility view. Full model discovery queries the embedded node directly.

## Local runtime capacity

```kotlin
node.runtimeCapacity("exact-serving-id")?.let { capacity ->
    println("${capacity.executionLanes} lanes, ${capacity.contextTokensPerLane} tokens per lane")
    println("${capacity.contextPoolTokens} pooled tokens, observed at ${capacity.capturedAtUnixMs}")
}
```

`LaneCapacity` fields are `ULong`. This reads the latest native observation,
including busy lanes, without HTTP or a reservation. Unknown, unsupported,
unavailable or incomplete capacity returns `null`; stopped nodes throw. The
timestamp is the oldest observation in Unix milliseconds; callers choose the
freshness policy. The total pool is not a per-request context limit.

## Live runtime metrics

```kotlin
for (sample in node.runtimeMetrics("exact-serving-id")) {
    println(listOf(sample.sharedKvPool, sample.activeRequests,
        sample.waitingRequests, sample.decodeTokensPerSecond, sample.decodeCapturedAtUnixMs,
        sample.l2, sample.l3))
}
```

Each entry is a local instance. A missing gauge is `null`.

Optional `l2` and `l3` snapshots report cache usage and budget in bytes and
cumulative hits and misses. The disk tier also reports bytes read and written.
L3 is shared by local runtimes, so use one snapshot per node for disk totals.

## Document OCR

```kotlin
val page = node.models.list(MeshModelQuery(workloadClass = "document_ocr", available = true))
val model = page.data.firstOrNull() ?: error("No OCR provider is available")
val pdfBytes = java.io.File("scan.pdf").readBytes()
val response = node.inference.documentOcr(pdfBytes,
    DocumentOcrOptions(model = model.id, filename = "scan.pdf",
        contentType = "application/pdf", responseFormat = "json", maxPages = 10))
val pages = response.json()
```

OCR uploads the original binary bytes to `/mesh/v1/documents/ocr`; an empty document
is rejected. Provider status, content type and body are preserved. OCR raises
`OpenAIRequestException` for non-2xx by default; `raiseForStatus = false`
returns the raw response. Generic `inference.request`/`requestJson` also check status by default,
matching the other SDKs. **Migration:** pass `raiseForStatus = false` to retain
the previous raw-response behavior, then optionally call
`response.errorForStatus()` later. For plain text or Markdown,
read `response.body` instead of decoding JSON.

## Additional mesh memberships

```kotlin
val team = node.addMembership(MeshMembershipConfig(name = "team",
    joinTokens = listOf(inviteToken), trustedOwners = listOf(ownerId), apiPort = 9338u))
val memberships = node.memberships()
val removed = node.removeMembership("team")
```

Memberships have independent identities, owner allowlists and peers. An empty
allowlist admits nobody. Adding an existing name replaces the membership under
the Rust core's validation/recovery rules. The native model catalog queries the
primary mesh; it never combines independent memberships implicitly.

## Full embedded-node configuration

Use the `mesh` object to configure models, workers, plugins, and other Mesh
settings in memory. Omit the configuration to use the native startup defaults.
See the [in-memory configuration guide](../../docs/SDK.md#in-memory-node-configuration).

`Node.fromConfig(JsonObject)` forwards the complete Rust
`EmbeddedMeshNodeConfig` schema, including relay/bind settings, publication,
trust/admission, storage, serving limits and timeout configuration.

```kotlin
val config = Json.parseToJsonElement("""
    {"mode":"client","network":{"enumerate_host":false},
     "storage":{"isolated_config":true},"startup_timeout":{"secs":30,"nanos":0}}
""").jsonObject
val node = Node.fromConfig(config)
node.start()
```

The whole object is passed unchanged: keys and enum strings use snake_case,
omitted fields use native defaults, and unknown keys are rejected by the core.
Full-config `mode` is `client`, `serve_only`, or `serve` (combined); the
full-config default is combined, matching Rust. The existing `Node(...)`
constructor keeps its client default and Kotlin convenience arguments.

## Native inference tasks

Run typed inference with a running node and a model ID from native discovery.
The default routing prefers the local provider and can use a peer. Select
local-only routing to keep the request on the current node.

The request variants cover embeddings, reranking, speech synthesis,
structured decisions, file transcription, document OCR, image similarity,
depth estimation, and image classification. Local ONNX media tasks require
a native build with the `onnx-task-runtime` feature and compatible ONNX
Runtime libraries for its target platform.

```kotlin
import uniffi.mesh_ffi.TaskRequestNative
import uniffi.mesh_ffi.TaskResponseNative
import uniffi.mesh_ffi.TaskRoutingNative
import uniffi.mesh_ffi.TaskUploadNative

// node is a running combined node with these workload models configured.
val vectors = node.runTask("embedder", TaskRequestNative.Embed(listOf("mesh inference")),
    TaskRoutingNative.LOCAL_ONLY)
if (vectors is TaskResponseNative.Embed) println(vectors.embeddings.firstOrNull())

val pages = node.runTask("ocr", TaskRequestNative.Ocr(
    TaskUploadNative(pdfBytes, "scan.pdf", "application/pdf"), "1-2", null),
    TaskRoutingNative.LOCAL_ONLY)
if (pages is TaskResponseNative.Ocr) println(pages.text)
```

Cancellation of the awaiting coroutine signals the native request. The
native task exception includes its kind, model, and supported operations.
