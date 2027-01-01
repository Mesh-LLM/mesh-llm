// Run from an app that installed @mesh-llm/sdk-client. Pass an invitation file,
// then an optional model ID. This example sends one request to a remote peer.
'use strict'

const { readFileSync } = require('node:fs')
const { Node } = require('@mesh-llm/sdk-client')

async function main(inviteFile, model = 'mesh') {
  if (!inviteFile) throw new Error('Usage: node client.cjs <invite-file> [model]')
  const token = readFileSync(inviteFile, 'utf8').trim()
  const node = Node.create({ joinTokens: [token] })
  try {
    await node.start()
    const { data } = await node.models.list({ available: true, kind: 'llm' })
    if (!data.length) throw new Error('No chat model is available on this mesh')
    const messages = [{ role: 'user', content: 'Say hello in one sentence.' }]
    for await (const event of node.inference.streamChatCompletions({ model, messages, max_tokens: 32 })) {
      if (event.type === 'sse' && !event.done) {
        process.stdout.write(event.json()?.choices?.[0]?.delta?.content ?? '')
      }
    }
    process.stdout.write('\n')
  } finally {
    await node.stop()
  }
}

main(process.argv[2], process.argv[3]).catch(error => {
  console.error(error.message)
  process.exitCode = 1
})
