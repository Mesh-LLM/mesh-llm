# mesh-llm-nodejs

N-API bindings for the two MeshLLM Node.js packages. The default `embedded-runtime` feature exposes the full SDK, including client, serve and combined roles and native runtime management. With default features disabled, `client-only` binds the outbound mesh transport and model catalog from `mesh-llm-client`.

Use the [Node.js build and usage guide](../../docs/sdk/node.md#join-a-mesh-with-the-lightweight-addon) to build either package and exercise the client against a serving peer.
