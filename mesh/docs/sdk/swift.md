# Swift SDK

## Read local runtime capacity

For a plugin chat model, the host reads capacity from the endpoint's
`GET /v1/models` health probe at startup and about every 15 seconds.
The first positive `context_length` or `max_model_len` gives tokens per lane.
The first positive `max_concurrent_requests` or `parallel` gives the lane
count, which defaults to one. Without a context size, capacity is unknown.
You can read capacity before listing models. A registered built-in backend
takes precedence even when its capacity is unknown.

For a started serving node and an exact local serving ID:

```swift
if let capacity = try await node.runtimeCapacity("exact-serving-id") {
    print(capacity.executionLanes, capacity.contextTokensPerLane,
          capacity.contextPoolTokens, capacity.capturedAtUnixMs)
}
```

`LaneCapacity` fields use `UInt64`. Each call reads the latest published
observation without HTTP. Busy lanes count toward capacity; this does not reserve
resources. `nil` means unknown, unsupported, unavailable, or incomplete capacity.
Stopped nodes throw. The timestamp is the oldest observation in Unix milliseconds;
callers choose a freshness policy for long-running inference. Do not use the total
pool as a per-request context limit.

Add the tagged Swift package to `Package.swift`:

```swift
dependencies: [
    .package(url: "https://github.com/Mesh-LLM/mesh-llm", from: "0.81.0"),
],
targets: [
    .target(name: "YourApp", dependencies: [
        .product(name: "MeshLLM", package: "mesh-llm"),
    ]),
]
```

The release XCFramework supports arm64 macOS, Mac Catalyst, iOS devices, and
iOS simulators. Intel Apple machines are not supported for MeshLLM inference.

The Swift package exposes one embedded `Node` with `.client`, `.serve`, and
`.combined` roles. `.serve` is serve-only.

```swift
let node = try Node(mode: .client, autoJoin: true)
try await node.start()
let models = try await node.inference.listModels()
let response = try await node.inference.chatCompletions([
    "model": models[0].id,
    "messages": [["role": "user", "content": "Hello"]],
])
try await node.stop()
```

Use `joinTokens: [token]` to join a mesh by token. To serve local models, use
`mode: .serve` or `.combined` and supply `models: [modelRef]`. Serving requires
a matching native runtime. The previous `Client` and in-memory owner keypair
constructor are removed; `ownerKeyPath` accepts a Mesh LLM keystore path.

Streaming uses `node.inference.streamChatCompletions(...)` or
`streamResponses(...)`. See [runtime artifacts](../SDK.md#native-runtime-artifacts).

Join tokens locate a mesh; private membership requires enforced
[admission control](../MESHES.md#ownership-and-admission-control).

## Thinking effort levels

`listModels()` returns each model with the effort strings the provider observed
in its loaded chat template:

```swift
let model = try await node.inference.listModels()
    .first { $0.thinkingEfforts?.contains("high") == true }
if let model {
    let response = try await node.inference.chatCompletions([
        "model": model.id,
        "messages": [["role": "user", "content": "Explain lock ordering."]],
        "reasoning_effort": "high",
    ])
}
```

`thinkingEfforts` is `nil` when the provider is older or has not probed the
model, and empty when the template exposes no effort levels. The list is an
observation of the template, not a guarantee that generation obeys it.

## Discover advertised models

`node.models` queries the embedded mesh directly for all advertised workloads,
including local and remote OCR, speech, embedding, decision and LLM models.

```swift
let page = try await node.models.list()
let query = MeshModelQuery(workloadClass: "document_ocr", available: true, limit: 50)
let ocr = try await node.models.list(query)
let model = try await node.models.get("org/model@revision#profile")
for provider in model.providers {
    print(provider.providerId, provider.workloadClass as Any, provider.runtime as Any)
}
if let cursor = ocr.nextCursor {
    var nextQuery = query
    nextQuery.cursor = cursor
    let next = try await node.models.list(nextQuery)
}
```

The result types are `MeshModelPage`, `MeshModel`, `MeshModelProvider` and
`MeshModelRuntime`. Optional facts remain absent when unknown; string-valued
workloads normalize unrecognized peer values to `unknown`; the original workload
string is not preserved. Kinds are string-valued. Open-ended metadata uses
`ModelJSONValue`. Filters combine with AND; preserve them when continuing a page.

Runtime limits, capability evidence, thinking controls and plugin requirements apply
to their provider. A model's operation list means at least one provider offers
each operation. `node.inference.listModels()` remains the LLM-only compatibility
view. Full discovery does not make an OpenAI HTTP request.

## Native inference tasks

Use `node.runTask` with a model ID from native discovery and a
`TaskRequestNative` case. The default routing prefers a compatible local
provider and can send your audio, documents, or images to a peer. Choose
`.localOnly` to keep inputs on this device.

```swift
let result = try await node.runTask(
    model: "embedder", request: .embed(input: ["mesh inference"]), routing: .localOnly
)
if case .embed(let embeddings, _) = result { print(embeddings.first ?? []) }
```

Cancelling the awaiting Swift task signals the native request.
`TaskErrorNative` contains the error kind, model when available, and operations.
See [examples for all nine tasks](../../docs-site/content/sdks/sdk-swift.mdx#native-inference-tasks)
for request constructors and result cases.

## Document OCR

```swift
let page = try await node.models.list(
    MeshModelQuery(workloadClass: "document_ocr", available: true))
if let model = page.data.first {
    let response = try await node.inference.documentOcr(
        Data(contentsOf: URL(fileURLWithPath: "scan.pdf")),
        options: DocumentOcrOptions(model: model.id, filename: "scan.pdf",
            contentType: "application/pdf", responseFormat: "json", maxPages: 10))
    let pages = try response.jsonObject()
}
```

OCR uploads PDF/image bytes to `/mesh/v1/documents/ocr` and preserves the provider's
status, content type and body. It raises `OpenAIRequestFailure` for non-2xx by
default; `raiseForStatus: false` returns the raw response. Generic
`inference.request` also checks status by default, matching the other SDKs.
**Migration:** pass `raiseForStatus: false` to retain the previous raw-response
behavior, then optionally call `response.errorForStatus()` later.
Plain text/Markdown responses use `response.body`; JSON uses `jsonObject()`.

## Additional mesh memberships

```swift
let team = try await node.addMembership(MeshMembershipConfig(
    name: "team", joinTokens: [inviteToken], trustedOwners: [ownerId], apiPort: 9338))
let memberships = try await node.memberships()
let removed = try await node.removeMembership("team")
```

A membership has an independent node identity, owner allowlist and peer set.
An empty owner allowlist admits nobody. Adding the same name replaces its
membership under the Rust core's validation/recovery rules. The native model
catalog queries the primary mesh and does not merge separate memberships.

## Full embedded-node configuration

`Node.fromConfig` passes a `[String: ModelJSONValue]` object through to the
complete Rust `EmbeddedMeshNodeConfig` schema. It exposes the same relay, bind,
publication, trust/admission, storage, serving-limit and timeout settings.

```swift
let node = try Node.fromConfig([
    "mode": .string("client"),
    "network": .object([
        "join_tokens": .array([.string(inviteToken)]),
        "enumerate_host": .bool(false)
    ]),
    "startup_timeout": .object(["secs": .number(30), "nanos": .number(0)])
])
try await node.start()
```

The object preserves snake_case keys and native enum strings. Native defaults
apply to omitted fields and unknown keys are rejected. Full-config `mode`
values are `client`, `serve_only` and `serve` (combined); its default is
combined, matching Rust. The existing `Node(...)` convenience constructor keeps
its client default and Swift argument names.

## Live transcription

The node must have a local speech model loaded. Embedded transcription uses
typed in-process audio/event channels; remote-only models fail at startup.
Closing a session, dropping either native half, or shutting down the node
cancels the backend. Explicit Rust network sessions remain available through
`LiveTranscription::start` when mesh relaying is needed.

```swift
let session = try await node.startLiveTranscription(LiveTranscriptionOptions(
    model: "speech-model", sampleRate: 16000, turnDetection: nil,
    stepMs: 400, tentative: true))
do {
    try await session.sendAudio(pcm16Samples)
    try await session.commit()
    if let event = try await session.nextEvent() {
        print(event)
    }
    let remainingEvents = try await session.stop()
    print(remainingEvents)
} catch {
    await session.close()
    throw error
}
```

Supply signed 16-bit mono samples, or use `sendAudioF32` for float samples.
`stepMs` accepts 200 to 5000 ms; `nil` keeps the node's 1000 ms default.
Shorter steps run more transcription passes. `tentative` defaults to `false`.

Confirmed deltas are append-only. Recognition errors in confirmed text cannot
be corrected by later passes or the completed event. Shorter transcription
intervals do not guarantee better recognition accuracy.

Native transcription failures end the session after an error event. Start a
new session to retry. Request-validation errors may leave the session open.

Each `tentative` event replaces the previous unconfirmed text for its `itemId`;
empty text clears it. Append `delta` text to the confirmed transcript and let
`completed` replace the whole turn, including tentative text. Read events
concurrently with microphone input. `stop()` finishes the turn and returns
unread events; `close()` abandons the session.
## Structured inference failures

`OpenAIRequestFailure.details` and `OpenAIStreamFailure.details` expose typed
`InferenceErrorDetails` with `message`, `type`, `code` and `param`:

```swift
do {
    _ = try await node.inference.chatCompletions(request)
} catch let error as OpenAIRequestFailure {
    if error.details?.code == "context_length_exceeded" {
        // Compact the conversation before retrying.
    } else {
        throw error
    }
}
```

Inspect stream failures the same way. The original status and body remain
available. `details` is `nil` for transport failures or an unstructured body;
missing optional fields stay `nil`. Unknown codes are preserved.
