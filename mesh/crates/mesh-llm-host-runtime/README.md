# mesh-llm-host-runtime

`mesh-llm-host-runtime` composes the host-side mesh node runtime. It wires
model resolution, local serving, discovery, networking, runtime state, plugins,
the management API, and the shipped CLI entrypoint used by the `mesh-llm`
binary.

This crate is being split so reusable CLI, TUI, SDK, and embeddable runtime
surfaces can be published and consumed independently.

## ONNX task models

The `onnx-task-runtime` feature (in the default features) serves Skippy's ONNX
task models — document OCR, image text similarity, depth estimation and image
classification — from this crate. It turns on Skippy's `onnx` and `onnx-coreml`
features, which bring ONNX Runtime into the build.

A build without the feature still resolves, lists and proxies those models to a
peer that serves them; only local execution is unavailable, and a local `.onnx`
model reference fails with an error naming the feature. The `mesh-llm` binary
enables it by default; SDK and embedding crates leave it off so their graphs
stay free of `ort-sys` and its native libraries.

Builds with the feature also need directories Cargo does not create and the
`ort-sys` build script writes into: `examples/` and `deps/` under the profile
directory, plus the same two under `<profile>/build`, which is where its own
build-script output places them.
[`scripts/prepare-ort-build-dirs.sh`](../../../scripts/prepare-ort-build-dirs.sh)
creates them for the plain and per-target directories; the shared
[setup action](../../../.github/actions/setup/action.yml), `mesh/scripts/build-host.sh`
and `mesh/scripts/build-windows.ps1` call it before they build.

## Provider evidence

A plugin becomes a peer evidence verifier by declaring a namespace and handler in its manifest; see the [plugin contract](../mesh-llm-plugin/README.md#peer-evidence-verification). Mesh registers the verifier of a plugin running when it starts, so it refuses a verifier that starts lazily, and runs at most one verifier. It accepts the declaration only from an OS-authenticated plugin process, and a restart that declares a different verifier fails. A verifier that never initializes leaves the node running without one, like any other plugin that fails to start; once its first connection has initialized, the node keeps its declaration even if that connection drops before the node starts.

While a verifier is loaded, a host accepts third-party peer descriptions only from origin-signed records, and only from a provider it accepts, so a client cannot plant peers for the host to dial; a node that joins through a client's invite therefore learns no one else until it reaches an accepted provider. It relays, lists in mesh discovery and routes inference only to providers whose signed evidence the verifier currently accepts, so an unverified provider reaches only its direct peers. Pure clients need no verdict to use the mesh, but the host does not relay them to other nodes, forward plugin frames they address to other peers, or dial back the addresses in their legacy direct-path requests. Where every host runs a verifier, client counts, such as the one behind the `max_clients` discovery cap, therefore cover only a host's own direct clients. Any peer may give a node its first mesh ID, but only a provider it accepts can move a public node to a lower one; evidence is judged under the node's current mesh ID, so the move follows the provider's first verdict. A provider that published no evidence under the verifier's namespace is ineligible without a verifier call. Verification runs in the background when peers change, a verifier restarts or a verdict expires; gossip and routing only read the cached verdicts, and a newly accepted provider is relayed at once. A verifier shutdown makes its providers ineligible until it is verified again. An already accepted provider keeps getting its signed records verified even when free identities fill the signature-verification sender table; a provider not yet accepted waits for a free entry. The checks cover a buyer's choice of seller: split placement and stage transport keep their usual membership checks and do not consult evidence, so the peers a node places split stages on need no verdict from it, and additional mesh memberships do not apply verifiers. A node takes remote stage claims and loads only from a provider it accepts, so a client cannot make it fetch a model, start a stage or contact the peers a topology names; a split coordinator therefore needs a verdict at every node it places a stage on, and its first load waits for that verdict. Stop stays open, bound to the stage's coordinator, so a coordinator whose verdict lapsed can still tear its stages down.

## Embedded lifecycle regression tests

From the workspace root, run the real SDK startup-cancellation and join-stop
scenarios (isolated child processes, loopback networking, no model required):

```sh
just with-lld cargo test -p mesh-llm-host-runtime --no-default-features --features dynamic-native-runtime --lib sdk::embedded_lifecycle_tests
```

The opt-in download and inference scenarios also require a compatible installed
native runtime. Set `MESH_LLM_NATIVE_RUNTIME_BUNDLE_DIR` when using a prepared
runtime bundle. Download `tinyllamas/stories15M-q4_0.gguf` from the Hugging Face
[`ggml-org/models` repository](https://huggingface.co/ggml-org/models/tree/main/tinyllamas)
and set `MESH_EMBEDDED_TEST_GGUF` to its absolute local path. The test verifies
SHA-256 `66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739`.

```sh
MESH_EMBEDDED_TEST_GGUF=/absolute/path/stories15M-q4_0.gguf \
  just with-lld cargo test -p mesh-llm-host-runtime --no-default-features --features dynamic-native-runtime --lib sdk::embedded_lifecycle_tests -- --include-ignored
```

The download fixture holds an actual HTTP transfer open until cancellation;
the join fixture observes an actual QUIC dial before stopping. Successful stop
must release listeners and permit restart on the same ports. A separate
caller-pool regression holds the caller's blocking worker after the runtime
join and checks that the QUIC port is already free, so deferred socket cleanup
cannot make `stop()` report success early. The inference scenario cancels the
download, restarts serving in the same process, and checks nonempty generated
output through the OpenAI endpoint. Child deadlines turn
leaked runtime threads into failures rather than hanging the test runner.
These tests cover SDK lifecycle and native inference, not the Buzz UI or a
multi-machine community mesh.
