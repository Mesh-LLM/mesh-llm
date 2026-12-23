'use strict'

const { Buffer } = require('node:buffer')
const { addAbortListener } = require('node:events')
const { isUint8Array } = require('node:util').types

class TaskError extends Error {
  constructor({ kind, message, model, operations = [] }) {
    super(message)
    this.name = 'TaskError'
    this.kind = kind
    this.model = model
    this.operations = operations
  }
}

/** Run a typed native task and keep its cancellation registration tied to this call. */
async function runTask(handle, createCancellation, model, request, { routing = 'local_first', signal } = {}) {
  if (signal?.aborted) {
    throw new TaskError({ kind: 'cancelled', message: 'task request cancelled' })
  }

  let body
  let uploadBytes
  try {
    body = JSON.stringify(encodeRequest(request, upload => {
      const { bytes, filename, contentType } = upload
      if (!isUint8Array(bytes)) throw new TypeError('task upload bytes must be a Uint8Array')
      uploadBytes = Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength)
      return { bytes: '', filename, content_type: contentType }
    }), requireFiniteNumber)
  } catch (error) {
    throw new TaskError({ kind: 'invalid_request', message: error.message, model })
  }

  const cancellation = createCancellation()
  const listener = signal && addAbortListener(signal, () => cancellation.cancel())
  try {
    // Serialization may run user getters. Recheck synchronously in case one
    // aborted the signal before the listener was in place.
    if (signal?.aborted) cancellation.cancel()
    const outcome = JSON.parse(await handle.runTaskJson(model, body, routing, cancellation, uploadBytes))
    if ('Err' in outcome) throw new TaskError(outcome.Err)
    return decodeResponse(outcome.Ok)
  } finally {
    listener?.[Symbol.dispose]()
  }
}

function requireFiniteNumber(field, value) {
  if (typeof value === 'number' && !Number.isFinite(value)) {
    throw new TypeError(`task request field ${field} must be finite`)
  }
  return value
}

function encodeRequest(request, encodeUpload) {
  switch (request.task) {
    case 'rerank': {
      const { topN, ...fields } = request
      return { ...fields, top_n: topN }
    }
    case 'synthesize': {
      const { responseFormat, ...fields } = request
      return { ...fields, response_format: responseFormat }
    }
    case 'transcribe': {
      const { audio, ...fields } = request
      return { ...fields, audio: encodeUpload(audio) }
    }
    case 'ocr': {
      const { document, maxPages, ...fields } = request
      return { ...fields, document: encodeUpload(document), max_pages: maxPages }
    }
    case 'image_similarity':
    case 'classify': {
      const { image, topK, ...fields } = request
      return { ...fields, image: encodeUpload(image), top_k: topK }
    }
    case 'depth': {
      const { image, outputResolution, ...fields } = request
      return { ...fields, image: encodeUpload(image), output_resolution: outputResolution }
    }
    default:
      return request
  }
}

function decodeResponse(response) {
  switch (response.task) {
    case 'rerank':
      return { ...response, results: response.results.map(({ relevance_score, ...document }) => ({
        ...document, relevanceScore: relevance_score
      })) }
    case 'synthesize': {
      const { audio, content_type, ...fields } = response
      return { ...fields, audio: Buffer.from(audio, 'base64'), contentType: content_type }
    }
    case 'decide':
      return { probabilities: {}, ...response }
    case 'transcribe':
      return { segments: [], ...response }
    case 'ocr':
      return { markdown: '', ...response }
    case 'image_similarity':
    case 'classify': {
      const { score_type, ...fields } = response
      return { ...fields, scoreType: score_type }
    }
    case 'depth':
      if (!response.preview) return response
      return { ...response, preview: {
        ...response.preview, pixels: Buffer.from(response.preview.pixels, 'base64')
      } }
    default:
      return response
  }
}

module.exports = { TaskError, runTask }
