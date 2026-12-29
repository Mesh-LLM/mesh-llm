# MeshLLM Node SDK

The package exposes one real embedded `Node` with client, serve-only, and
combined roles. The legacy thin `Client` is removed. See the
[node usage guide](../../docs/sdk/node.md) for current constructors,
streaming, role selection, and native runtime requirements.

For an outbound-only native client, use `npm run build:client` and `npm run pack:client` here, then install the generated `@mesh-llm/sdk-client` tarball. The [runnable client example](example/client.cjs) is included with the client tarball. See the [client API and compatibility checks](../../docs/sdk/node.md#join-a-mesh-with-the-lightweight-addon).

The `serve` role serves local models; `combined` also permits mesh inference.
Client mode starts no native serving runtime. Supply a Mesh LLM owner keystore
path through `ownerKeyPath`/`owner_key_path` if owner identity is required.

Discover every model advertised in the node's mesh through the native SDK:

```js
const page = await node.models.list()
const ocr = await node.models.list({ workloadClass: 'document_ocr', available: true })
const detail = await node.models.get('org/model@revision#profile')
const next = page.next_cursor
  ? await node.models.list({ cursor: page.next_cursor })
  : null
```

`models` includes LLMs, OCR, speech, embedding, decision, and unknown workloads,
both local and peer-advertised. Queries use camelCase options; result objects
retain the Mesh HTTP API's snake_case fields. Filters combine with AND; retain
the same filters when continuing a page. Runtime limits, capability evidence,
thinking controls and plugin channel requirements are observations under each `provider`.
They do not guarantee every replica has those properties. Missing facts remain
absent. `inference.listModels()` remains the LLM-only compatibility view.

## Local runtime capacity

```js
const capacity = await node.runtimeCapacity('exact-serving-id')
if (capacity !== null) {
  console.log(capacity.executionLanes, capacity.contextTokensPerLane,
    capacity.contextPoolTokens, capacity.capturedAtUnixMs)
}
```

Fields are `bigint`. This reads the latest native observation, including busy
lanes, without HTTP or a reservation. Unknown, unsupported, unavailable or
incomplete capacity returns `null`; stopped nodes reject. The timestamp is the
oldest observation in Unix milliseconds; callers choose the freshness policy.
The total pool is not a per-request context limit.

## Run native inference tasks

`node.runTask(model, request, options)` runs a typed task through the embedded
node. The default routing policy, `local_first`, prefers a compatible local
provider and can select a peer. Choose `local_only` to require a provider on
this node. Pass an `AbortSignal` to cancel a queued or active task.

```js
const { TaskError } = require('@mesh-llm/sdk')

async function embedHere(node, model, texts, signal) {
  try {
    const result = await node.runTask(model, { task: 'embed', input: texts }, {
      routing: 'local_only',
      signal
    })
    return result.embeddings
  } catch (error) {
    if (error instanceof TaskError && error.kind === 'model_unavailable') {
      console.error('No local embedder is available', error.model, error.operations)
    }
    throw error
  }
}
```

Use a model ID from the SDK catalog; the provider must advertise the requested
operation. Here are requests for the other native workloads. The variables
`audioBytes`, `pdfBytes` and `imageBytes` are Node Buffers or Uint8Arrays.

```js
const choiceSchema = {
  type: 'object',
  properties: { choice: { type: 'string', enum: ['keep', 'discard'] } },
  required: ['choice'],
  additionalProperties: false
}
const image = { bytes: imageBytes, filename: 'image.png', contentType: 'image/png' }

const requests = {
  rerank: { task: 'rerank', query: 'shipping', documents: ['shipping', 'returns'], topN: 1 },
  speech: { task: 'synthesize', input: 'Hello', responseFormat: 'wav' },
  decision: { task: 'decide', input: 'Keep the receipt?', schema: choiceSchema },
  transcript: { task: 'transcribe', audio: { bytes: audioBytes, filename: 'audio.wav' }, language: 'en' },
  document: { task: 'ocr', document: { bytes: pdfBytes, filename: 'scan.pdf' }, pages: '1-2' },
  similarity: { task: 'image_similarity', image, labels: ['cat', 'dog'], topK: 1 },
  depth: { task: 'depth', image, outputResolution: 'native', preview: true },
  classes: { task: 'classify', image, topK: 3 }
}
const result = await node.runTask(model, requests.document, { routing: 'local_only' })
console.log(result.text)
```

Responses retain the request's `task` discriminator. Binary fields such as
synthesized audio and depth-preview pixels are returned as Node Buffers. For
local OCR, image similarity, depth and classification, build the addon with the
ONNX task runtime on a supported target using
`MESH_NODE_ONNX_TASK_RUNTIME=1 npm run build:native`. The default addon build
keeps that runtime optional.

## Live runtime metrics

```js
const samples = await node.runtimeMetrics('exact-serving-id')
for (const sample of samples) {
  console.log(sample.sharedKvPool, sample.activeRequests, sample.waitingRequests,
    sample.decodeTokensPerSecond, sample.decodeCapturedAtUnixMs, sample.l2, sample.l3)
}
```

Each entry is a local instance. A missing gauge is omitted.

Optional `l2` and `l3` snapshots report cache usage and budget in bytes and
cumulative hits and misses. The disk tier also reports bytes read and written.
L3 is shared by local runtimes, so use one snapshot per node for disk totals.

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

Use the `mesh` object to configure models, workers, plugins, and other Mesh
settings in memory. Omit the configuration to use the native startup defaults.
See the [in-memory configuration guide](../../docs/SDK.md#in-memory-node-configuration).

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
