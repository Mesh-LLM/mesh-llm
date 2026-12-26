# Stage sessions (`stage_session.v1`)

A plugin can authorize work and settle completed work for each stage of a split
inference. Mesh supplies authenticated peer identities and enforces a work
ceiling. The plugin owns pricing, how the two parties exchange authorizations,
reservations, settlement and recovery.

## Enable on each participating node

Configure a startup plugin and set `MESH_LLM_STAGE_SESSION_PLUGIN` in the
node's environment to its exact configured name. Leave the variable unset to
keep stage sessions disabled. Declaring the capability alone grants no access.
The selected plugin must be running and authenticated when the coordinator
claims a stage, when the stage loads and when a session opens.
Mesh checks the launched process against the OS identity of the control
connection. The host pins each session to that process, including across
extension and final report calls. A replacement process cannot take over.

The buyer is the Mesh node coordinating the split. Its plugin authorizes each
remote stage. Each executing node also authorizes its own stages, including
stage zero. The HTTP caller and the node forwarding activations never supply
the buyer identity. An operator opting in accepts responsibility for requests
admitted to that coordinator. Use the OpenAI exchange hooks for client policy,
single-node payments or admission based on the client request.

## Execution and failure

Before claiming a split, the coordinator checks every selected worker in
parallel over `mesh.stage-session.probe` version 1. The worker replies with
one byte (`0` disabled, `1` enabled, `2` plugin unavailable). A worker that
closes the probe without replying can only join an unmetered split.
If this check detects mismatched settings or an unavailable plugin, the
coordinator stops before changing stage ownership. The check grants no work
and does not reserve workers. If a plugin stops after the check, one worker
may already have accepted the new coordinator when another refuses its claim.

The coordinator sends metered claims and loads over `mesh.stage-session.load`
version 1 using the existing Skippy request and response formats. The worker
checks that both nodes agree on stage sessions before a claim can displace
the current coordinator. It checks again before loading the stage. With
sessions disabled on both sides, claims and loads use the ordinary Skippy
control stream.

Older workers reject the unknown stream. If a worker closes it without
replying, check that its version supports stage sessions. After correcting
a settings mismatch, restart the affected workers first, then restart the
coordinator. The coordinator does not automatically retry a rejected startup.

The coordinator opens a direct authenticated `mesh.stage-session` version 1
stream per remote stage and attempt. Both ends derive the model revision and
layer range from their own stage loads. The worker checks the stream peer
against the coordinator of that load. A local stage uses the same binding
without a network hop. A peer with no session support or a missing selected
plugin blocks the metered request. There is no fallback to unmetered execution.

Before the first batch, the coordinator requests 256 positions. It rounds
larger cumulative requirements up to the next multiple of 256 and waits for
every stage to approve before dispatch. Repeated or older ceilings do not
increase the allowance. Approvals already issued on a partially refused
extension end with the failed attempt. An inference retry uses a new attempt.
Skippy reserves queued and running work before execution. Only successful
target-model work counts, including rejected candidates that were verified.
Skipped cache positions and draft-model operations do not count. A worker
can complete more work than its successor if forwarding fails.

The counters describe model execution. For example, an uncached 255-token
text prompt can produce 254 prefill positions because the final prompt token
is the input to the first decode step. Use the worker's completed positions
for settlement. OpenAI usage describes the client exchange separately.

Closing admission prevents new local work immediately. The coordinator collects
final reports in the background, so a slow worker cannot delay a completed
answer. The worker drains pending reservations before reporting. Loss of the
control stream produces a local failure report. A worker can expire an idle
session after five minutes without
updates, pending work or progress. The buyer allows 30 seconds for a worker
response. The buyer checks the sum of the reported positions against the
highest cumulative count approved for dispatch. For example, if the request
needed 10 positions out of a grant of 256, a report of 11 produces
`unknown` with `usage: null`. A report authenticates the sender but cannot
prove the worker performed the computation. Plugins must reconcile lost replies, process
restarts and abandoned reservations using the complete binding. Keep durable
replay history in the plugin. The worker also rejects simultaneous opens and
remembers the most recent 4,096 closed attempts on a loaded stage.

If a request fails with `stage_authorization_failed`, check the coordinator
logs for the plugin name or the affected stage and the cause of the refusal. The
HTTP response omits internal authorization and transport details.

On graceful shutdown, Mesh stops accepting new sessions and allows up to
five seconds for pending work and plugin reports to drain. The buyer waits
up to one second for a remote report during shutdown before recording
`unknown`. A crash or an expired shutdown deadline can interrupt delivery.

The initial interface covers split text inference and causal readouts.
Metered split multimodal prompts are refused because projected positions
are only known after native prefill. Ordinary serving remains unchanged
when stage sessions are disabled.

## Implement the handler

Declare `mesh_llm_plugin::stage_session::stage_session()` in the manifest and
register `SimplePlugin::with_stage_session` or implement `Plugin::stage_session`.
The Rust SDK checks for `stage_session.v1` in the host's initialize request.
Older hosts cannot run a plugin requiring that capability. The existing
protocol version and calls for other plugins are unchanged.

The host sends `InvokeServiceRequest` with kind `SERVICE_KIND_STAGE_SESSION`
and service name `stage_session.v1`. This service has no MCP or HTTP projection.
The JSON payload contains the same `session` object throughout the attempt.

| Field | Meaning |
| --- | --- |
| `role` | `buyer` at the coordinator for a remote stage, `worker` where the stage executes, including stage zero |
| `buyer_id`, `worker_id` | Mesh endpoint identities from the direct buyer and worker control connection, independent of the peer forwarding activations |
| `attempt_id` | One inference attempt |
| `topology_id`, `run_id`, `stage_id` | Admitted topology, run and stage |
| `model_revision` | Model manifest SHA-256 |
| `layer_start`, `layer_end` | First layer and exclusive upper bound |

**Authorize.** `{"phase":"authorize","session":{…},"work_limit":256}`
requests an absolute ceiling across prefill, decode and verification positions.
Approve with `{"decision":"allow","work_limit":256}` or return
`{"decision":"deny"}`. An increase from 256 to 512 authorizes 256 additional
positions. Use the full binding as the reservation key, persist the highest
authorized limit and make repeated calls idempotent. A timeout can leave the
plugin with a reservation even if Mesh never received the approval.

**Finish.** `phase` is `finish`. The request includes `session`, `outcome` and
`usage`. For `completed`, `failed`, `cancelled` and `expired`, usage is the
worker's completed `prefill_tokens`, `decode_tokens` and `verify_tokens`.
`completed` covers Skippy execution through the final output flush. It
does not confirm that the HTTP client received the response.
A failed pipeline can still have completed work. If the buyer cannot confirm
the final report it receives `outcome: "unknown"` with `usage: null`. Reconcile
that reservation independently. Acknowledge a recorded report with
`{"decision":"recorded"}`.

Each plugin call has a two-second deadline including queueing. Missing,
malformed or mismatched approvals grant no additional work. Mesh attempts one
terminal call per binding. A crash or missing acknowledgement can leave
delivery uncertain. Plugins should persist terminal records idempotently and
expire or reconcile abandoned reservations.

## Local test fixture

The [stage-session example](../../crates/mesh-llm-plugin/examples/stage-session.rs)
logs incoming events and enforces a test ceiling without making payments.
Build the example from the repository root with
`just with-lld cargo build -p mesh-llm-plugin --example stage-session` and set
the command path in each node's configuration.

```toml
[[plugin]]
name = "stage-session"
command = "/absolute/path/to/target/debug/examples/stage-session"
```

Set the following in each host's environment. Use a private, distinct log
path on each node because the fixture records peer and model identifiers.

```sh
export MESH_LLM_STAGE_SESSION_PLUGIN=stage-session
export STAGE_SESSION_LOG=/absolute/path/to/stage-events.jsonl
export STAGE_SESSION_LIMIT=256
```

The fixture logs denied requests too. Omit `STAGE_SESSION_LIMIT` to approve
all requested ceilings during a test.

To exercise the example over the host's authenticated process connection,
run the following after building it.

```sh
STAGE_SESSION_EXAMPLE="$PWD/target/debug/examples/stage-session" \
  cargo test -p mesh-llm-host-runtime --lib stage_session_example_runs -- --ignored
```
