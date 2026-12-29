# Virtual Model Plugins

Status: design contract for the first implementation slice.

A virtual model is an OpenAI-compatible model advertised by `mesh-llm` whose
response is orchestrated by a plugin instead of proxied to one inference
endpoint. Examples include a mixture-of-agents committee, an agent loop, or a
router that selects a concrete model per request.

This contract extends the process plugin protocol. It does not extend the
native serving plugin ABI: native serving plugins participate inside one model
decode, while virtual-model plugins own request-level orchestration.

## Ownership Boundary

The host owns:

- OpenAI HTTP ingress and `/v1/models` projection;
- model-id collision checks and virtual-model registry state;
- admission, deadlines, cancellation, authentication, and usage accounting;
- concrete model discovery and local, mesh, or provider dispatch;
- response framing and client stream lifetime.

The plugin owns:

- orchestration policy and any plugin-local session state;
- choosing concrete models from the host-provided candidate snapshot;
- constructing nested inference requests;
- combining nested results into the virtual model response.

The plugin must not open its own public OpenAI endpoint. It uses the existing
control connection for small calls and negotiated side streams for streaming
payloads.

## Request Flow

```text
client
  -> OpenAI ingress
  -> virtual-model registry
  -> host invokes plugin handler
       -> plugin asks host to infer with a concrete model
            -> local model, mesh peer, or external provider
       <- normalized inference result
  <- plugin result
  <- host-framed OpenAI response
```

The first implementation is buffered chat completions. Streaming is additive:
the host and plugin negotiate an event stream correlated to the same request.
A streaming virtual model is framed by the host from the plugin's complete
body: the buffered chat completion is translated into the matching
`/v1/chat/completions`, `/v1/responses`, or Anthropic Messages
`/v1/messages` event sequence, so `message.tool_calls` reaches the client as
`function_call` items or tool-use blocks instead of being flattened to text.
Because that body only arrives once the plugin's turn is over, a route that
declares `progress_lines` also gets a head-first progress drip while the turn
runs (see the manifest section).

## Manifest

Add a distinct virtual-model declaration rather than overloading
`EndpointManifest`. An endpoint says where an external server lives; a virtual
model says which plugin handler owns an advertised model id.

```proto
message PluginManifest {
  // Existing fields remain unchanged.
  repeated VirtualModelManifest virtual_models = 13;
}

message VirtualModelManifest {
  string model_id = 1;
  string handler = 2;
  repeated string input_modalities = 3;
  repeated string output_modalities = 4;
  bool supports_tools = 5;
  bool supports_streaming = 6;
  bool requires_candidates = 7;
  repeated string progress_lines = 8;
}
```

`progress_lines` are the lines the host drips onto a *streaming* caller while
the plugin's single response is still in flight. A virtual-model turn is one
request/response exchange, so without them a streaming caller sees no bytes at
all — not even response headers — until the turn finishes. The host commits the
response head, drips the declared lines into the caller's reasoning channel
(`reasoning_content` for chat completions, `response.reasoning_text.delta` for
the Responses API, a `ping` event for the Anthropic Messages protocol), and
then writes the buffered body as a continuation of the same stream. Lines play
once in order, then the last one repeats. Leave the field empty (the default)
for a model whose turn is short enough not to need it.

Committing the head up front has two consequences: the plugin's
result-derived headers only reach the caller on the non-streaming path, and a
plugin-side rejection of a streaming request is delivered in-band — HTTP 200,
an error event, then the stream sentinel — because the status is already on the
wire.

V1 validation rules:

- `model_id` and `handler` are non-empty;
- a plugin may declare each model id once;
- model ids may not collide with a concrete, built-in, or another plugin's
  virtual model;
- a model is advertised only while its plugin is healthy;
- a model with `requires_candidates` is advertised only while at least one
  concrete model is reachable;
- undeclared handlers cannot be invoked.

## Host-to-Plugin Invocation

The host invokes a new typed service kind on the existing request/response
control channel:

```proto
message InvokeVirtualModelRequest {
  string model_id = 1;
  string handler = 2;
  string request_json = 3;
  string candidate_snapshot_json = 4;
  optional uint64 deadline_unix_ms = 5;
}

message InvokeVirtualModelResponse {
  string response_json = 1;
  bool is_error = 2;
}
```

`request_json` is a normalized OpenAI request with the requested virtual model
preserved. The host assigns a correlation id in the envelope. Propagating an
explicit cancellation notification for that id, including cancellation of all
nested inference when the client disconnects, remains a requirement for the
later cancellation slice. The current buffered bridge bounds nested calls with
request timeouts but does not yet propagate client-disconnect cancellation.

## Plugin-to-Host Inference

Plugin-originated calls use the reserved request-id range already used by
`PluginContext::open_mesh_stream`. The implemented Rust request carries a
concrete model id, an OpenAI-compatible JSON body, and an optional timeout:

```rust
HostInferenceRequest {
    model_id: String,
    single_model_only: bool,
    target_node_id: Option<String>,
    request: serde_json::Value,
    timeout_ms: Option<u64>,
}
```

Register the virtual model in the manifest, bind the declared handler on a
`VirtualModelRouter`, and pass one `HostInferenceRequest` to
`PluginContext::infer`:

```rust
fn plugin(metadata: PluginMetadata) -> SimplePlugin {
    let manifest = plugin_manifest![
        virtual_model("mesh-agent", "chat").supports_tools(true)
    ];
    let mut router = VirtualModelRouter::new();
    router.add_raw(
        operation_with_schema("chat", "Run an agent turn", serde_json::Map::new()),
        |request, context| {
            let context = context.owned();
            Box::pin(async move {
                let invocation: VirtualModelInvocation = request.arguments()?;
                structured_tool_result(handle_mesh_agent(invocation, context).await)
            })
        },
    );
    SimplePlugin::new(metadata)
        .with_manifest(manifest)
        .with_virtual_model_router(router)
}

async fn handle_mesh_agent(
    invocation: VirtualModelInvocation,
    context: PluginContext<'static>,
) -> anyhow::Result<VirtualModelResponse> {
    let candidate = choose_route(&invocation.candidates)?;
    let response = context
        .infer(HostInferenceRequest {
            model_id: candidate.model_id.clone(),
            single_model_only: false,
            target_node_id: candidate.target_node_id.clone(),
            request: invocation.request,
            timeout_ms: Some(60_000),
        })
        .await?;
    Ok(VirtualModelResponse {
        status_code: response.status_code,
        body: response.body,
        headers: response
            .served_by
            .map(|host| vec![("x-mesh-served-by".into(), host)])
            .unwrap_or_default(),
        event_stream: false,
    })
}
```

The Mixture-of-Agents plugin
([Mesh-LLM/moa-plugin](https://github.com/Mesh-LLM/moa-plugin),
`crates/mesh-llm-moa-plugin/src/lib.rs`) is the complete conformance example.
Install it with `mesh-llm plugins install Mesh-LLM/moa-plugin` (the `mesh-moa`
short name resolves once the plugin catalog lists it); the installed copy
starts with the host, and the committee then overrides non-streaming text
chat to `mesh`, while streaming and media keep core routing. A `[[plugin]]`
entry named `mesh-moa` in `~/.mesh-llm/config.toml` (or the file passed with
`--config`) is an override — `enabled = false` in it keeps the installed
copy from starting. With a single eligible model, or when
every eligible model is under 10B parameters or of unknown size, the plugin
answers from one model and sets no `x-moa-*` headers. Operator-blocked peers are omitted
from candidate snapshots.

Host inference accepts concrete model ids by default. `single_model_only`
defaults to `false` when omitted, preserving existing plugin JSON requests.
Set it to `true` to allow `model_id: "mesh"` (or the deprecated `"auto"`
alias): the host resolves that directive through core single-model routing,
without re-entering an installed virtual-model override. Normal eligibility,
placement affinity, admission, health, and pre-response failover still apply.
All other registered virtual model ids, including the caller, remain rejected;
this flag does not enable virtual-to-virtual composition.

The bypass is host-internal: the RPC bridge registers a random, one-use request
identity for its loopback call and revokes it when the call ends. An ordinary
HTTP caller cannot disable overrides by adding `single_model_only` to its JSON
or inventing an `x-request-id`. No mesh wire fields are changed. Older hosts
ignore the additive JSON field and continue rejecting nested directives, so a
plugin requiring this feature must use a host version that implements it.
Rust plugin source using a `HostInferenceRequest` literal must initialize the
new field when updating the SDK.

### Candidate Specialties And Host Decisions

Hosts that advertise `host_capabilities::VIRTUAL_MODEL_DECISIONS`
(`"virtual_model_decisions.v1"`) in `InitializeRequest.host_capabilities`
include per-placement specialist and System One metadata on each
`VirtualModelCandidate`:

- `supports_system_one: bool` — `true` when that specific placement advertises
  System One `/v1/decisions` support;
- `specialties: Vec<VirtualModelSpecialty>` — `{ domain, scope, description }`
  entries advertised by that placement (empty for generalists, including peers
  configured with `specialties = []`).

Plugins on capable hosts can also call `PluginContext::decide` with a
`HostDecisionRequest` (`model_id`, `target_node_id`, `request`, `timeout_ms`)
over the `"inference/decisions"` control RPC to evaluate `POST /v1/decisions`
questions (for example, pre-routing to a domain specialist or running
position-swapped answer arbitration inside an opt-in `virtual_model("mesh")`
plugin such as `Mesh-LLM/moa-plugin`) while preserving the active request's
private scope, trust policy, and target headers. Older candidate snapshots
deserialize `supports_system_one` as `false` and `specialties` as empty.

## Routing And Affinity Hooks

Virtual-model orchestration chooses *which model* should handle a nested call.
Affinity chooses *where* an eligible instance of that model should run. Keep
those policies separate so every nested call still receives mesh admission,
health, cache-locality, and sticky-routing behavior.

An optional affinity hook runs only after the host applies hard eligibility:

```text
host trust/admission/capability filter
  -> optional plugin candidate ranking
  -> host validates and clamps the result
  -> host dispatches and records the outcome
```

The rank request contains opaque target ids and a bounded snapshot of locality,
health, RTT, capacity/queue signals, and cache-affinity evidence. Request
context contains host-derived session, explicit cache-key, and stable scaffold
hashes by default; it does not disclose raw prompt text to a generic routing
plugin.

The plugin may reorder or remove eligible candidates. It may not invent a
target, restore a host-rejected target, bypass admission or trust, or weaken a
required model capability. The host uses its current deterministic affinity
logic when the plugin is absent, unhealthy, times out, or returns an invalid
ranking.

`PluginContext::infer` should make this policy explicit:

```rust
context
    .infer(
        route.model,
        request.with_reasoning_effort(route.effort),
        RoutingPolicy::PluginHook("affinity"),
    )
    .await
```

`RoutingPolicy::HostDefault` remains the safe default. A named hook must be
declared by the calling plugin; the host rejects ambiguous or undeclared hooks.
A later protocol slice may add `RequireTarget`, but only for a target already
present in the host's eligible snapshot.

## Gossip Extensions

Plugins already subscribe to `PEER_UP`, `PEER_DOWN`, and `PEER_UPDATED`, can
use declared mesh channels, and contribute healthy external inference models
to the host's normal model advertisement. They do not currently have a typed
initial peer snapshot or a bounded way to add plugin-specific advisory data to
peer announcements.

Add host-governed gossip extensions rather than exposing the gossip encoder:

```proto
message GossipExtensionManifest {
  string namespace = 1;
  uint32 schema_version = 2;
  GossipVisibility visibility = 3;
  uint32 max_bytes = 4;
}

message PluginGossipAdvertisement {
  string namespace = 1;
  uint32 schema_version = 2;
  bytes payload = 3;
  uint64 expires_at_unix_ms = 4;
}
```

A plugin submits a namespaced value and TTL to the host. The host validates
the declared namespace and schema, enforces fixed size/rate/TTL and public vs
private visibility limits, and publishes the value as a self-reported advisory
claim. Compatible values are exposed through an initial peer snapshot and
subsequent peer events.

Plugin gossip may not overwrite endpoint identity, ownership/trust,
admission, role, hardware, serving-model truth, or the host's core
cache-affinity evidence. Direct-peer-only propagation should be the default;
transitive propagation requires an explicitly reviewed schema and bound.

## Optional MoA plugin

The Mixture-of-Agents plugin ships from
[Mesh-LLM/moa-plugin](https://github.com/Mesh-LLM/moa-plugin). A fresh install
enables it at startup; reinstalling the same release preserves an existing
install's enabled state, so run `mesh-llm plugins enable mesh-moa` to re-enable
a copy disabled earlier. Configuration can also override startup: a
`[[plugin]] name = "mesh-moa"` entry with `enabled = false` keeps the installed
copy from starting. A healthy plugin registration can override the core
`mesh` directive only for eligible non-streaming text chat requests.
