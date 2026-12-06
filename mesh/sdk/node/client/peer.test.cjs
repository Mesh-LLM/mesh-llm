// Run with an installed client-only package and a real serving peer.
'use strict'

const assert = require('node:assert/strict')
const { readFileSync } = require('node:fs')
const { resolve } = require('node:path')
const test = require('node:test')
const { Node, OpenAIRequestError } = require(process.env.MESH_NODE_CLIENT_PACKAGE
  ? resolve(process.env.MESH_NODE_CLIENT_PACKAGE) : '@mesh-llm/sdk-client')

test('an installed client discovers and calls a remote serving peer', { timeout: 120_000 }, async () => {
  const invite = readFileSync(process.env.MESH_NODE_CLIENT_INVITE_FILE, 'utf8').trim()
  const model = process.env.MESH_NODE_CLIENT_MODEL
  assert.ok(model, 'set MESH_NODE_CLIENT_MODEL to the exact serving ID')
  assert.throws(() => Node.create({ mode: 'serve' }), /client mode/)
  assert.throws(() => Node.create({ consolePort: 3131 }), /Unsupported/)
  const node = Node.create()
  try {
    assert.equal((await node.status()).running, false)
    await assert.rejects(node.models.list(), /not running/)
    await node.start()
    await node.start()
    await assert.rejects(node.joinToken('invalid'))
    await node.joinToken(invite)

    const page = await node.models.list({ kind: 'llm', available: true })
    assert.ok(page.data.some(entry => entry.id === model))
    const entry = await node.models.get(model)
    assert.ok(entry.providers.some(p => !p.local && p.available))
    assert.deepEqual((await node.models.list({ kind: 'llm', available: false })).data.filter(m => m.id === model), [])
    await assert.rejects(node.models.list({ limit: 0 }), /limit/)
    const first = await node.models.list({ limit: 1 })
    if (first.next_cursor) {
      const second = await node.models.list({ limit: 1, cursor: first.next_cursor })
      assert.notEqual(first.data[0].id, second.data[0].id)
    }
    assert.ok((await node.inference.listModels()).some(entry => entry.id === model))
    const body = { model, messages: [{ role: 'user', content: 'Count from one to ten.' }], max_tokens: 8, temperature: 0 }
    const completion = await node.inference.chatCompletions(body)
    assert.ok(completion.choices[0].message.content)
    assert.ok(completion.usage.completion_tokens > 0)

    let text = ''
    let done = false
    for await (const event of node.inference.streamChatCompletions(body)) {
      if (event.type === 'sse') {
        if (event.done) done = true
        else text += event.json().choices?.[0]?.delta?.content ?? ''
      }
    }
    assert.ok(text)
    assert.ok(done)
    const automatic = await node.inference.chatCompletions({ messages: body.messages, max_tokens: 8 })
    assert.ok(automatic.usage.completion_tokens > 0)
    const responsesBody = { model, input: 'Hello', max_output_tokens: 16 }
    const result = await node.inference.responses(responsesBody)
    assert.ok(result.output.some(item => item.type === 'message'))
    let responseCompleted = false
    for await (const event of node.inference.streamResponses(responsesBody)) {
      if (event.type === 'sse' && !event.done && event.json()?.type === 'response.completed') responseCompleted = true
    }
    assert.ok(responseCompleted)
    const invalid = { ...body, messages: 'invalid' }
    const invalidResponse = await node.inference.request('/v1/chat/completions', invalid, { raiseForStatus: false })
    assert.equal(invalidResponse.statusCode, 400)
    assert.ok(invalidResponse.json().error.message)

    const missing = { ...body, model: 'unavailable-test-model-2136' }
    const response = await node.inference.request('/v1/chat/completions', missing, { raiseForStatus: false })
    assert.ok(response.statusCode >= 400)
    assert.ok(response.json().error.message)
    await assert.rejects(node.inference.chatCompletions(missing), OpenAIRequestError)
    await assert.rejects(node.inference.streamChatCompletions(missing).next(), OpenAIRequestError)

    for (const suffix of ['@private', '@incognito']) {
      await assert.rejects(node.inference.chatCompletions({ ...body, model: model + suffix }), OpenAIRequestError)
    }

    const long = { ...body, max_tokens: 350, ignore_eos: true }
    const stream = node.inference.streamChatCompletions(long)
    const firstEvent = await stream.next()
    assert.equal(firstEvent.value.type, 'started')
    await node.inference.cancel(firstEvent.value.requestId)
    await assert.rejects(async () => { for await (const event of stream) void event }, /cancel/i)
    const early = node.inference.streamChatCompletions(long)
    await early.next()
    await early.return()

    const active = node.inference.streamChatCompletions(long)
    await active.next()
    await node.stop()
    await assert.rejects(async () => { for await (const event of active) void event }, /cancel/i)
    await assert.rejects(node.models.get(model), /not running/)
    await node.start()
    assert.equal((await node.status()).running, true)
  } finally {
    await node.stop()
    await node.stop()
  }
})
