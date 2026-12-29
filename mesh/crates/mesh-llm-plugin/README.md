# mesh-llm-plugin

`mesh-llm-plugin` owns the plugin author API and shared plugin wire protocol
types used by host-side plugin runtimes and external plugins.

Plugin authors can keep using `mesh_llm_plugin::models` for managed-model selections. Exchange grants and their failure policy are available from `mesh_llm_plugin::openai_exchange`. The host configuration crate retains its existing paths to the same Rust types. Existing plugin packages use the same wire format.

This crate includes:

- the plugin protobuf schema at `proto/plugin.proto`
- generated plugin protocol types exposed through `mesh_llm_plugin::proto`
- typed helpers for plugin manifests, operations, resources, prompts, tasks,
  mesh events, HTTP bindings, MCP projections, host-projected web UI bundles,
  and side-stream I/O

Plugins that declare web UI use the `web_ui`, `web_ui_bundle`, `web_ui_page`,
and `web_ui_config_section` manifest builders. Declarative runtimes can place
config schemas under `config: [...]` and UI declarations under `web_ui: [...]`
in `plugin!`, alongside their real handlers. Macro fields remain in declaration
order: `metadata`, optional `startup_policy`, `provides`, `config`, `web_ui`,
`mesh`, `events`, `mcp`, `http`, `inference`, then lifecycle hooks. The v1
contract is local, same-origin, trusted, and projection-only; see
[`mesh/docs/plugins/README.md`](../../docs/plugins/README.md) and its maintained
[`web UI exemplar`](../../docs/plugins/exemplars/web-ui/README.md).

Host-only orchestration, process lifecycle, plugin config loading, MCP bridge
hosting, and built-in plugin wiring should remain in the host crate for now and
move later to a dedicated plugin-host crate. Keep this crate focused on the
stable API and protocol surface that plugin authors can depend on.

## Stage sessions

Use [`stage_session`](src/stage_session.rs) to authorize split inference and
record completed work per stage. See the [plugin contract](../../docs/plugins/stage-sessions.md)
and [test fixture](examples/stage-session.rs).

## Mesh events

A plugin gets the event kinds it declares, in order. The host doesn't wait for a slow plugin: it queues the events, and drops them when too many wait. Once the plugin takes events again, it gets `PEER_DOWN` for each peer it had heard of that is gone, with only `peer_id` set, and then `PEER_UP` for each peer the node knows, or `PEER_UPDATED` if it declares that and not `PEER_UP`. Handle `PEER_UP` for a peer you already know as an update, and don't expect to hear of every peer that came and went.

## Documents under `/.well-known/`

A plugin that declares the `well_known.v1` capability has its buffered `GET` binding at `/.well-known/<name>` (one segment) served at that path on the node's origin too, with no arguments and its JSON unchanged. The management API serves it: loopback only unless `--listen-all` is set, and anyone who can reach the path gets the document, so keep nothing private in it. An older host ignores the capability and serves only the namespaced route. The path also needs the connected process to be the one the host launched: a plugin behind a script that starts a child process answers 502 there.

## Invocation callbacks

Hosts and SDK runtimes negotiate `invocation_callbacks.v1` during initialization.
The host assigns an optional `invocation_id` to forwarded RPC and service calls.
`PluginContext::request_host` and `notify_host` echo it automatically, including
from a context retained with `owned()`. Keep that invocation context when spawning
work; a fresh context has no callback owner.

Capable plugins can serve concurrent MCP calls. The host routes each callback to
its exact originating session and rejects missing, unknown, or finished IDs.
Callbacks already running may finish, but cannot keep a completed invocation open
for new callbacks. Legacy plugins retain per-plugin serialization. The new proto3
fields are optional, and the protocol version and existing field numbers stay
unchanged.

## Model sources

A plugin declares `model_source()` in its manifest and registers a handler with
`SimplePlugin::with_model_source` to acquire model files from alternate
transports — private corporate registries, S3/GCS/R2, local NAS, CDNs,
BitTorrent, or IPFS — while the host keeps every policy boundary: source
ordering (`[downloads].sources` and per-model `download_sources`), SHA-256
verification, atomic cache commits, offline enforcement, and peer stage-fetch
isolation. The handler serves the eight `model_source.v1` operations
(`availability`, `resolve`, `search`, `describe`, `fetch`, `cancel`,
`read_range`, `notify_cached`) as typed `ModelSourceRequest`/`ModelSourceResponse`
values; the service is host-private (`SERVICE_KIND_MODEL_SOURCE`) and never
projected as MCP or plugin HTTP. The declaration defaults to `required(true)`,
so the plugin fails to initialize on a host that does not list the
`model_source.v1` host capability; set `required(false)` to degrade instead.
See [`mesh/docs/plugins/model-source.md`](../../docs/plugins/model-source.md)
for the full contract and trust model.

## Approving bound operations

An operator can make the host ask your plugin before it dispatches a bound
operation (`approve_operations`). Declare
`capability(host_capabilities::OPERATION_APPROVAL)` and an operation named
`operation_approval::OPERATION` taking `OperationApprovalRequest` and returning
`OperationApprovalDecision`. A caller that knows which request an operation is
for sends `operation_approval::METHOD` with a `BoundOperationRequestV2` when the
host lists that capability. The rules are in the
[plugin guide](../../docs/plugins/README.md#approving-bound-operations).

## Virtual model decisions and candidate specialties

Hosts listing `host_capabilities::VIRTUAL_MODEL_DECISIONS`
(`"virtual_model_decisions.v1"`) populate per-placement `supports_system_one`
and `specialties` (`Vec<VirtualModelSpecialty>`) on `VirtualModelCandidate`
snapshots and accept `PluginContext::decide(HostDecisionRequest)` over the
`"inference/decisions"` control RPC. Both additions are backwards-compatible at
`PROTOCOL_VERSION` 3; see [`mesh/docs/plugins/virtual-models.md`](../../docs/plugins/virtual-models.md).

## Peer evidence verification

A plugin declares `peer_evidence::peer_evidence_verifier(namespace, handler)` alongside its operation handler. Contract version 1 uses `PeerEvidenceVerificationRequest` and `PeerEvidenceVerificationResult` over the existing operation transport. Hosts reject unsupported versions, empty or oversized namespaces/handlers and undeclared handlers, and run at most one verifier. A host treats a provider that published no evidence as ineligible without calling the verifier. Plugins that require this contract must check the `peer_evidence.v1` host capability during initialization.

Publish with `context.request_host("PublishPeerEvidence", ...)`: `{"evidence": ...}` publishes a JSON reference of at most 1,024 encoded bytes under the declared namespace, and `{"evidence": null}` stops publishing it. A request can fail before the node is ready for it, for example with "plugin manager unavailable" during startup, and the host does not queue it, so send it again until it succeeds. Withdrawing does not revoke evidence: a peer that has not yet received the record without it may rely on the old evidence until its verdict expires, so a deadline should not outlast what backs the evidence. A peer that receives that record treats the provider as ineligible at once. Publishing uses the identity services, and a verifier decides which providers the host routes to in its own mesh (additional mesh memberships do not apply it), so a plugin that publishes or verifies must run as an OS-authenticated process, and a restarted verifier must declare the same namespace and handler. The verifier receives the provider's authenticated node ID, the local mesh ID (empty until known) and the provider's evidence from its signed record; acceptance is plugin policy. Return `valid_until` in Unix seconds; a verdict that depends on no external state may use a far deadline, since a verifier restart discards all verdicts. A rejection may give a `reason`, which the host logs. It applies at once, and one without a future `valid_until` is checked again after a few seconds. Handler errors, malformed results and timeouts leave a provider that is not yet accepted ineligible; when renewing an acceptance, they keep it until it expires. Either way the host asks again after a few seconds.
