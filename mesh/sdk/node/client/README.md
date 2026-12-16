# MeshLLM Node.js client

This native addon joins a mesh by invitation and calls remote inference. It authenticates the invited peer, enforces signed-invite admission requirements and opens an outbound mesh connection and needs no local model, HTTP listener or GPU.

Use Node.js 24 or later. Download the tarball and matching checksum for your platform from the same release. For example, on Apple silicon, replace VERSION with the numeric release version.

```sh
shasum -a 256 -c mesh-llm-sdk-client-VERSION-darwin-arm64.tgz.sha256
npm install ./mesh-llm-sdk-client-VERSION-darwin-arm64.tgz
node node_modules/@mesh-llm/sdk-client/example/client.cjs ./invite.txt
```

The example sends one chat request. Keep the invitation file private. Supply an exact model ID as a second argument to choose a specific model.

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
