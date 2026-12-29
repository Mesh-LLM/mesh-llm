# Node.js SDK

## Join a mesh with the lightweight addon

Use `@mesh-llm/sdk-client` with Node.js 24 or later to call remote models without installing a local runtime. Each release target has a separate npm tarball. Download the matching `.tgz` and `.tgz.sha256` from the same release. Choose `darwin-arm64`, `linux-x64`, `linux-arm64` or `win32-x64`. For example, on Linux x64, replace VERSION with the numeric release version.

```sh
sha256sum -c mesh-llm-sdk-client-VERSION-linux-x64.tgz.sha256
npm install ./mesh-llm-sdk-client-VERSION-linux-x64.tgz
node node_modules/@mesh-llm/sdk-client/example/client.cjs ./invite.txt
```

The [client example](../../sdk/node/example/client.cjs) lists available models and streams one chat response. Supply a specific model ID after the path to the invitation file, or omit it for automatic routing.

| Operation | Client API |
| --- | --- |
| Join by invitation and manage the connection | `Node.create({ joinTokens })`, `start`, `joinToken`, `status`, `stop` |
| Query the mesh catalog | `models.list`, `models.get`, `inference.listModels` |
| Call a remote JSON endpoint, including embeddings or reranking | `inference.request`, `chatCompletions`, `responses` |
| Receive events or cancel a request | `inference.stream`, `streamChatCompletions`, `streamResponses`, `cancel` |

The serving peer must support the requested operation and media. Local serving, runtime installation, binary document uploads and live microphone sessions require `@mesh-llm/sdk`.

To build the client from source, use the repository Rust toolchain in `mesh/sdk/node`.

```sh
cd mesh/sdk/node
npm run build:client
npm run check:client-deps
npm run pack:client
```

Install the resulting tarball in your application with `npm install /path/to/mesh-llm-sdk-client-<version>.tgz`. A native build contains the binary for its target. The supported release targets are macOS arm64, Linux x64 and arm64 (glibc), and Windows x64 (MSVC). For a configured cross toolchain, set `CARGO_BUILD_TARGET` to its Rust target triple before the build.

```js
const { Node } = require('@mesh-llm/sdk-client')
const node = Node.create({ joinTokens: [process.env.MESH_INVITE] })
await node.start()
try {
  const { data } = await node.models.list({ kind: 'llm', available: true })
  if (!data.length) throw new Error('No model is available')
  const result = await node.inference.chatCompletions({
    model: data[0].id,
    messages: [{ role: 'user', content: 'Hello' }]
  })
  console.log(result.choices[0].message.content)
} finally {
  await node.stop()
}
```

The client reads model advertisements over native mesh gossip and opens inference streams directly to an available provider. Hugging Face model IDs include the exact GGUF filename when the provider advertises it. A quant-only ID such as `org/model:Q4_K_M` also works when it identifies a single artifact. For automatic chat requests, it selects an available advertised LLM and sends its concrete model ID. An invitation may point to a node that does not serve the model. Use `joinToken(token)` on a running client to add an invitation for the same mesh. Signed invitations enforce the mesh's admission policy. Meshes requiring owner credentials or a certified release build need the embedded SDK.

For generation requests, the client checks the estimated token budget against each provider's advertised context window. This applies to both named models and automatic routing (`mesh` or `auto`). Providers that omit their context size remain eligible. With a specific model ID, the client stays on that model. If every otherwise eligible replica has too little context, the client returns HTTP 503 with the model ID and the estimated number of tokens needed.

For automatic routing with tools, the client prefers providers that advertise tool support and falls back to other eligible providers if none do.

The client rejects serving and console configuration. Use the embedded SDK for private routing, automatic discovery and membership management. Set `MESH_NODE_ONNX_TASK_RUNTIME=1` when running `npm run build:native` to include the embedded ONNX task runtime. The flag has no effect on `build:client`.

To run the real-peer compatibility test, start a separate mesh node serving a model, then set `MESH_NODE_CLIENT_PACKAGE` to the installed client package directory, `MESH_NODE_CLIENT_INVITE_FILE` to a file containing its invitation, and `MESH_NODE_CLIENT_MODEL` to the exact advertised ID. Run `npm run test:client` from `mesh/sdk/node`. The test issues real inference requests.

To compare build cost, run `build:client` and `build:native` with separate empty `CARGO_TARGET_DIR` directories, the same release toolchain and job count, `RUSTC_WRAPPER=""` and `CARGO_INCREMENTAL=0`. Compare the resulting `.node` binaries for the same target. Use `cargo tree --locked -p mesh-llm-nodejs --no-default-features --features <profile> --edges normal,build` with `client-only` and `embedded-runtime` to inspect their dependency graphs.

## Read local runtime capacity

For a plugin chat model, the host reads capacity from the endpoint's
`GET /v1/models` health probe at startup and about every 15 seconds.
The first positive `context_length` or `max_model_len` gives tokens per lane.
The first positive `max_concurrent_requests` or `parallel` gives the lane
count, which defaults to one. Without a context size, capacity is unknown.
You can read capacity before listing models. A registered built-in backend
takes precedence even when its capacity is unknown.

For a started serving node and an exact local serving ID:

```js
const capacity = await node.runtimeCapacity('exact-serving-id')
if (capacity !== null) {
  console.log(capacity.executionLanes, capacity.contextTokensPerLane,
    capacity.contextPoolTokens, capacity.capturedAtUnixMs)
}
```

All fields are `bigint` to preserve unsigned native precision. Each call reads
the latest published observation without HTTP. Busy lanes count toward capacity;
this does not reserve resources. `null` means unknown, unsupported, unavailable,
or incomplete capacity. Stopped nodes reject the promise. The timestamp is the
oldest observation in Unix milliseconds; callers choose a freshness policy for
long-running inference. Do not use the total pool as a per-request context limit.

## Join with the embedded SDK

Install the package with `npm install @mesh-llm/sdk`. When developing from this
checkout, run `npm run build:native` in `mesh/sdk/node` before using the SDK.

The npm package exposes one embedded `Node` with `client`, `serve`, and
`combined` roles. `serve` is serve-only.

```js
const { Node } = require('@mesh-llm/sdk')
const node = Node.create({ mode: 'client', autoJoin: true })
await node.start()
const models = await node.inference.listModels()
const response = await node.inference.chatCompletions({
  model: models[0].id,
  messages: [{ role: 'user', content: 'Hello' }]
})
await node.stop()
```

Use `joinTokens: [token]` to join a mesh by token. To serve local models, choose
`mode: 'serve'` or `'combined'` and set `models: [modelRef]`. Serving requires a
matching native runtime. `ownerKeyPath` accepts a Mesh LLM keystore path. The
old `Client` and owner keypair hex constructor are removed.

Stream with `node.inference.streamChatCompletions(body)` or
`streamResponses(body)`. See [runtime artifacts](../SDK.md#native-runtime-artifacts).

Join tokens locate a mesh; private membership requires enforced
[admission control](../MESHES.md#ownership-and-admission-control).

## Thinking effort levels

`listModels()` returns model metadata including the effort strings observed in
the loaded chat template:

```js
const models = await node.inference.listModels()
const chosen = models.find((model) => model.metadata?.thinking_efforts?.includes('high'))
if (chosen) {
  const response = await node.inference.chatCompletions({
    model: chosen.id,
    messages: [{ role: 'user', content: 'Explain lock ordering.' }],
    reasoning_effort: 'high'
  })
}
```

`metadata.thinking_efforts` is absent when the provider is older or has not
probed the model, and `[]` when the template exposes no effort levels. The list
is an observation of the template, not a guarantee that generation obeys it.

## Discover advertised models

`node.models` queries the embedded node's mesh inventory directly, including
local and peer-advertised LLM, OCR, speech, embedding, decision and unknown models.
It does not use the OpenAI HTTP model list.

```js
const page = await node.models.list()
const ocr = await node.models.list({
  workloadClass: 'document_ocr',
  available: true,
  limit: 50
})
const model = await node.models.get('org/model@revision#profile')
for (const provider of model.providers) {
  console.log(provider.provider_id, provider.workload_class, provider.runtime)
}
```

Results use `MeshModelPage` with `data` and `next_cursor`. Query options are
camelCase; model fields retain the Mesh API's snake_case. Filters combine with
AND. Continue with the same filters and the returned cursor:

```js
const next = ocr.next_cursor
  ? await node.models.list({
      workloadClass: 'document_ocr',
      available: true,
      limit: 50,
      cursor: ocr.next_cursor
    })
  : null
```

A model's `operations` describe what at least one provider advertises. Runtime
limits, capabilities, thinking controls and plugin requirements stay under their
provider; they are not guarantees for every replica. Missing metadata means
unknown. `node.inference.listModels()` is the LLM-only compatibility view.

## Native inference tasks

`node.runTask(model, request, options)` takes a model ID from native discovery
and a request with a `task` discriminator. The default `local_first` prefers a
compatible local provider. Use `local_only` to require this node and pass an
`AbortSignal` for cancellation.

```js
const controller = new AbortController()
const result = await node.runTask('embedder', { task: 'embed', input: ['mesh inference'] }, {
  routing: 'local_only',
  signal: controller.signal
})
if (result.task === 'embed') console.log(result.embeddings[0])
```

A `TaskError` exposes `kind`, `model` when available, and `operations`.
See [examples for all nine tasks](../../docs-site/content/sdks/sdk-node.mdx#run-native-inference-tasks)
for the typed request and response fields.

## Document OCR

Discover an OCR provider, then submit the PDF or image bytes through Mesh:

```js
const { readFile } = require('node:fs/promises')
const page = await node.models.list({ workloadClass: 'document_ocr', available: true })
if (!page.data.length) throw new Error('No OCR provider is available')
const result = await node.inference.documentOcr(await readFile('scan.pdf'), {
  model: page.data[0].id,
  filename: 'scan.pdf',
  contentType: 'application/pdf',
  responseFormat: 'json',
  maxPages: 10
})
console.log(result.json())
```

OCR uses binary multipart upload to `/mesh/v1/documents/ocr`, including when the
provider is remote. It does not send the document through chat completion.
The response preserves provider status, content type and body. OCR raises
`OpenAIRequestError` for non-2xx by default; pass a third argument
`{ raiseForStatus: false }` to inspect a raw error response. Use `body` for
plain text or Markdown responses and `json()` for JSON.

## Additional mesh memberships

```js
const team = await node.addMembership({
  name: 'team', apiPort: 9338,
  joinTokens: [inviteToken], trustedOwners: [ownerId]
})
const memberships = await node.memberships()
const removed = await node.removeMembership('team')
```

Each membership has its own identity, owner allowlist and peers. An empty
allowlist admits nobody. Adding an existing name replaces its membership under
the same Rust validation/recovery rules. Model discovery queries the node's
primary mesh; it does not combine these independent meshes.

## Full embedded-node configuration

`Node.fromConfig(config)` accepts the complete Rust `EmbeddedMeshNodeConfig`
JSON schema, including network relays, bind settings, publication, admission
and trust policy, storage, serving limits and startup timeout. The exported
TypeScript `EmbeddedMeshNodeConfig` type describes these fields.

```js
const node = Node.fromConfig({
  mode: 'client',
  network: { join_tokens: [inviteToken], enumerate_host: false },
  storage: { isolated_config: true },
  startup_timeout: { secs: 30, nanos: 0 }
})
await node.start()
```

Keys and enum values use the Rust schema's snake_case without language-specific
filtering. Omitted fields use the Rust defaults; unknown fields are rejected by
the core. In this schema, `mode: 'serve'` means combined serving and inference,
while `'serve_only'` means serving without SDK inference. The full-config
default is combined, exactly as in Rust. Existing `Node.create()` keeps its
client default and camelCase convenience options.

## Live transcription

The node must have a local speech model loaded. Embedded transcription uses
typed in-process audio/event channels; remote-only models fail at startup.
Closing a session, dropping either native half, or shutting down the node
cancels the backend. Explicit Rust network sessions remain available through
`LiveTranscription::start` when mesh relaying is needed.

```js
const session = await node.startLiveTranscription({
  model: 'speech-model', sampleRate: 16000, turnDetection: null,
  stepMs: 400, tentative: true
})
try {
  await session.sendAudio(pcm16Samples)
  await session.commit()
  console.log(await session.nextEvent())
  console.log(await session.stop())
} finally {
  await session.close()
}
```

Supply signed 16-bit mono samples, or use `sendAudioF32` for float samples.
`stepMs` accepts 200 to 5000 ms; omission keeps the node's 1000 ms default.
Shorter steps run more transcription passes. `tentative` defaults to `false`.

Confirmed deltas are append-only. Recognition errors in confirmed text cannot
be corrected by later passes or the completed event. Shorter transcription
intervals do not guarantee better recognition accuracy.

Native transcription failures end the session after an error event. Start a
new session to retry. Request-validation errors may leave the session open.

Each `tentative` event replaces the previous unconfirmed text for its `item_id`;
empty text clears it. Append `delta` text to the confirmed transcript and let
`completed` replace the whole turn, including tentative text. Read events
concurrently with microphone input. `stop()` finishes the turn and returns
unread events; `close()` abandons the session.
## Structured inference failures

`OpenAIRequestError.details` exposes the backend's `message`, `type`, `code`
and `param` for both failed requests and streams. Check the code rather than
matching display text:

```javascript
try {
  await node.inference.chatCompletions({ model, messages })
} catch (error) {
  if (error instanceof OpenAIRequestError && error.details?.code === 'context_length_exceeded') {
    // Compact the conversation before retrying.
  } else {
    throw error
  }
}
```

Import `OpenAIRequestError` from `@mesh-llm/sdk`. `statusCode` and the raw `body`
remain available. `details` is `null` for transport failures or an unstructured
body; missing optional fields stay `null`. Unknown codes are preserved.
