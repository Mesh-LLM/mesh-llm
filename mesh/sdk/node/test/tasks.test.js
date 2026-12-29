'use strict'

const assert = require('node:assert/strict')
const { Buffer } = require('node:buffer')
const { getEventListeners } = require('node:events')
const test = require('node:test')
const { TaskError, runTask } = require('../tasks')

function cancellation() {
  return { cancel() { assert.fail('task already completed') } }
}

const bytes = new Uint8Array([0, 1, 2, 0]).subarray(1, 3)
const upload = { bytes, filename: 'input.bin', contentType: 'application/octet-stream' }
const wireUpload = { bytes: '', filename: 'input.bin', content_type: 'application/octet-stream' }
const schema = { type: 'object', properties: { choice: { type: 'boolean' } } }

const cases = [
  [
    { task: 'embed', input: ['alpha', 'beta'] },
    { task: 'embed', input: ['alpha', 'beta'] },
    { task: 'embed', embeddings: [[1, 2], [3, 4]], usage: { prompt_tokens: 2 } },
    { task: 'embed', embeddings: [[1, 2], [3, 4]], usage: { prompt_tokens: 2 } }
  ],
  [
    { task: 'rerank', query: 'alpha', documents: ['beta'], topN: 1 },
    { task: 'rerank', query: 'alpha', documents: ['beta'], top_n: 1 },
    { task: 'rerank', results: [{ index: 0, document: 'beta', relevance_score: 0.75 }] },
    { task: 'rerank', results: [{ index: 0, document: 'beta', relevanceScore: 0.75 }] }
  ],
  [
    { task: 'synthesize', input: 'Hello', voice: 'alloy', responseFormat: 'wav', speed: 1.25 },
    { task: 'synthesize', input: 'Hello', voice: 'alloy', response_format: 'wav', speed: 1.25 },
    { task: 'synthesize', audio: 'AQI=', content_type: 'audio/wav' },
    { task: 'synthesize', audio: Buffer.from([1, 2]), contentType: 'audio/wav' }
  ],
  [
    { task: 'decide', input: 'Choose', schema, steps: 2, samples: 3, think: 4 },
    { task: 'decide', input: 'Choose', schema, steps: 2, samples: 3, think: 4 },
    { task: 'decide', value: { choice: false }, confidence: 0.75, probabilities: { '/choice': 0.75 } },
    { task: 'decide', value: { choice: false }, confidence: 0.75, probabilities: { '/choice': 0.75 } }
  ],
  [
    { task: 'transcribe', audio: upload, language: 'en' },
    { task: 'transcribe', audio: wireUpload, language: 'en' },
    { task: 'transcribe', text: 'Hello', language: 'en', segments: [{ id: 0, start: 0, end: 1, text: 'Hello' }] },
    { task: 'transcribe', text: 'Hello', language: 'en', segments: [{ id: 0, start: 0, end: 1, text: 'Hello' }] }
  ],
  [
    { task: 'ocr', document: upload, maxPages: 1 },
    { task: 'ocr', document: wireUpload, max_pages: 1 },
    { task: 'ocr', text: 'Hello', pages: [{ page: 1, text: 'Hello', markdown: '' }] },
    { task: 'ocr', text: 'Hello', markdown: '', pages: [{ page: 1, text: 'Hello', markdown: '' }] }
  ],
  [
    { task: 'image_similarity', image: upload, labels: ['cat'], topK: 1 },
    { task: 'image_similarity', image: wireUpload, labels: ['cat'], top_k: 1 },
    { task: 'image_similarity', scores: [{ label: 'cat', score: 0.75 }], score_type: 'cosine_similarity' },
    { task: 'image_similarity', scores: [{ label: 'cat', score: 0.75 }], scoreType: 'cosine_similarity' }
  ],
  [
    { task: 'depth', image: upload, outputResolution: 'native', preview: true },
    { task: 'depth', image: wireUpload, output_resolution: 'native', preview: true },
    { task: 'depth', width: 2, height: 1, units: 'relative', values: [0, 1],
      preview: { width: 2, height: 1, encoding: 'grayscale_u8', pixels: 'AQI=' } },
    { task: 'depth', width: 2, height: 1, units: 'relative', values: [0, 1],
      preview: { width: 2, height: 1, encoding: 'grayscale_u8', pixels: Buffer.from([1, 2]) } }
  ],
  [
    { task: 'classify', image: upload, topK: 1 },
    { task: 'classify', image: wireUpload, top_k: 1 },
    { task: 'classify', scores: [{ label: 'cat', score: 0.75 }], score_type: 'model_output' },
    { task: 'classify', scores: [{ label: 'cat', score: 0.75 }], scoreType: 'model_output' }
  ]
]

test('each task projects its options and response through the native binding', async () => {
  for (const [request, wireRequest, wireResponse, response] of cases) {
    const token = cancellation()
    const handle = {
      async runTaskJson(model, body, routing, activeCancellation, uploadBytes) {
        assert.equal(model, 'owner/model@revision#profile')
        assert.deepEqual(JSON.parse(body), wireRequest)
        assert.equal(routing, 'local_only')
        assert.equal(activeCancellation, token)
        if (request.audio || request.document || request.image) {
          assert.deepEqual(uploadBytes, Buffer.from([1, 2]))
          assert.equal(uploadBytes.buffer, bytes.buffer)
        } else {
          assert.equal(uploadBytes, undefined)
        }
        return JSON.stringify({ Ok: wireResponse })
      }
    }
    assert.deepEqual(
      await runTask(handle, () => token, 'owner/model@revision#profile', request, { routing: 'local_only' }),
      response
    )
  }
})

test('native failures preserve their kind, model, and operations and release the abort listener', async () => {
  const controller = new AbortController()
  const handle = {
    async runTaskJson(model, _, routing) {
      assert.equal(routing, 'local_first')
      assert.equal(getEventListeners(controller.signal, 'abort').length, 1)
      return JSON.stringify({
        Err: { kind: 'unsupported', message: 'wrong operation', model, operations: ['rerank'] }
      })
    }
  }
  await assert.rejects(
    runTask(handle, cancellation, 'model', cases[0][0], { signal: controller.signal }),
    error => error instanceof TaskError && error.kind === 'unsupported' &&
      error.model === 'model' && error.message === 'wrong operation' &&
      assert.deepEqual(error.operations, ['rerank']) === undefined
  )
  assert.equal(getEventListeners(controller.signal, 'abort').length, 0)
  controller.abort()
})

test('a pre-aborted call never enters the addon', async () => {
  await assert.rejects(
    runTask({}, () => assert.fail('pre-aborted task must not create native state'), 'model', cases[0][0], {
      signal: AbortSignal.abort()
    }),
    error => error instanceof TaskError && error.kind === 'cancelled'
  )
})

test('abort reaches the active native call and the listener is released after it exits', async () => {
  const controller = new AbortController()
  let finish
  const cancellation = { cancel() { finish(JSON.stringify({ Err: { kind: 'cancelled', message: 'cancelled' } })) } }
  const handle = { runTaskJson() { return new Promise(resolve => { finish = resolve }) } }
  const pending = runTask(handle, () => cancellation, 'model', cases[0][0], { signal: controller.signal })
  controller.abort()
  await assert.rejects(pending, error => error instanceof TaskError && error.kind === 'cancelled')
  assert.equal(getEventListeners(controller.signal, 'abort').length, 0)
})

test('completion releases the abort listener before a later abort', async () => {
  const controller = new AbortController()
  const handle = { async runTaskJson() { return JSON.stringify({ Ok: cases[0][2] }) } }
  assert.deepEqual(
    await runTask(handle, cancellation, 'model', cases[0][0], { signal: controller.signal }),
    cases[0][3]
  )
  assert.equal(getEventListeners(controller.signal, 'abort').length, 0)
  controller.abort()
})

test('invalid binary inputs produce a typed error before entering the addon', async () => {
  const request = { task: 'ocr', document: { bytes: 'AQI=' } }
  await assert.rejects(
    runTask({}, () => assert.fail('invalid upload must not create native state'), 'model', request),
    error => error instanceof TaskError && error.kind === 'invalid_request' && error.model === 'model'
  )
})

test('non-finite request fields fail before entering the addon', async () => {
  const requests = [
    { task: 'synthesize', input: 'speech', speed: NaN },
    { task: 'rerank', query: 'query', documents: ['text'], topN: Infinity },
    { task: 'classify', image: { bytes: Buffer.from('image') }, topK: -Infinity },
    { task: 'ocr', document: { bytes: Buffer.from('scan') }, maxPages: NaN },
    ...['steps', 'samples', 'think'].map(field => ({
      task: 'decide', input: 'choice', schema: {}, [field]: Infinity
    }))
  ]
  for (const request of requests) {
    await assert.rejects(
      runTask({}, () => assert.fail('invalid number must not create native state'), 'model', request),
      error => error instanceof TaskError && error.kind === 'invalid_request' && error.model === 'model'
    )
  }
})

test('the native addon accepts a task and preserves typed failures', {
  skip: !process.env.MESHLLM_NODE_NATIVE_PATH
}, async () => {
  const { Node, TaskError: ExportedTaskError } = require('..')
  const node = Node.create()
  for (const [request] of cases) {
    await assert.rejects(
      node.runTask('model', request, { routing: 'local_only' }),
      error => error instanceof ExportedTaskError && error.kind === 'model_unavailable' && error.model === 'model'
    )
  }
  await assert.rejects(node.runTask('model', { task: 'undefined' }), {
    name: 'TaskError', kind: 'invalid_request'
  })
})
