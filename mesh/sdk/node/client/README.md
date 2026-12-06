# MeshLLM Node.js client

This native addon joins a mesh by invitation and calls remote inference. It authenticates the invited peer, enforces signed-invite admission requirements and opens an outbound mesh connection and needs no local model, HTTP listener or GPU.

```js
import sdk from '@mesh-llm/sdk-client'
const node = sdk.Node.create({ joinTokens: [process.env.MESH_INVITE] })
await node.start()
try {
  const { data } = await node.models.list({ kind: 'llm', available: true })
  if (!data.length) throw new Error('No serving peer is available')
  const body = { model: data[0].id, messages: [{ role: 'user', content: 'Hello' }] }
  for await (const event of node.inference.streamChatCompletions(body)) {
    if (event.type === 'sse' && !event.done) {
      process.stdout.write(event.json()?.choices?.[0]?.delta?.content ?? '')
    }
  }
} finally {
  await node.stop()
}
```

`models.list` and `models.get` read native mesh advertisements. `inference` supports JSON requests, chat completions, responses, streaming, cancellation and the compatibility model list. Breaking out of a stream cancels it. Starting without tokens allows a later `joinToken`.

The client uses the relays listed in its invitations. If a provider is reachable only through another relay, use `joinToken` with an invitation for the same mesh that includes that relay.

Use the default `@mesh-llm/sdk` package for local serving, owner keystores and certified release attestation, automatic mesh discovery, private routing, runtime installation, console, multiple memberships, binary document uploads and live microphone sessions.
