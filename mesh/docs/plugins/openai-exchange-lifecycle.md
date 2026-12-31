# OpenAI exchange lifecycle contract v1

An installed plugin can observe OpenAI exchanges and deny admission through the
authenticated generation-3 plugin connection. The feature capability is
`openai_exchange.v1`; the lifecycle contract version is `1`. No separate HTTP
server, MCP tool, owner private key, or unrestricted signing service is involved.
The [acceptance matrix](openai-exchange-acceptance.md) records which checks have
run. The [earlier design note](openai-exchange-lifecycle-design-note.md) is a
historical prototype, not this contract's normative definition.

External lifecycle connections must belong to the process launched by the host.
The host checks the OS peer PID on Unix sockets and Windows named pipes before
enabling this capability. An unavailable or mismatched PID fails closed.
Wrappers must `exec` the connecting plugin so it retains the launched PID.
An unverified connection cannot acquire lifecycle access through later grants
or call identity services. Host-owned in-process runners use a private duplex
connection. Ordinary plugins without lifecycle declarations keep their existing
protocol behavior.

Lifecycle callbacks and body-stream negotiation require an authenticated,
successfully initialized declaration on the connection generation receiving
them. Cached declarations from a disconnected generation cannot authorize a
replacement connection, including when grants were added after startup.

## Manifest requests and operator grants

The optional manifest `openai_exchange_hook` names a handler and requests
endpoints, phases, permissions, and resource limits. The private
`ServiceKind::OpenaiExchange` invokes that handler with JSON. A manifest cannot
grant itself access; access comes from one of two operator decisions:

- **Installation consent.** `mesh-llm plugins install` prints the full request
  (endpoints, phases, prompt/content access, identity bundle, signing
  delegation) before and as the package lands, and installing it grants exactly
  that request. The accepted request is recorded with the installed version in
  the plugin store. An update is accepted by running it, so an update that
  asks for more than the version it replaces is called out line by line at
  landing instead of being widened quietly.
- **Configuration grant.** A `[plugin.openai_exchange_grant]` table on the
  plugin's `[[plugin]]` entry replaces the installed request: it can narrow
  it, widen it, or remove it. An empty table, the header with no settings
  below it, removes it: the plugin runs without lifecycle access and no longer
  checks requests, even if it declares its hook as required. A table with any
  setting must be a complete grant; one that only spells out defaults, such as
  `admission = false`, is refused. Only this entry can grant access to a plugin
  that is configured without being installed from a package.

Revocation is either `plugins disable`/`plugins delete`, or a configuration
grant narrower than the installed request. A plugin that is installed but has
neither an installed request nor a configuration grant receives no events,
bodies, identity bundle, or delegation authority.

Supported endpoint names are `chat_completions`, `completions`, and `responses`.
Phase names are `request_received`, `backend_selected`, and `exchange_finished`.
The first phase precedes downstream dispatch. The selected phase observes the
effective request after core defaults and transformations, immediately before
backend dispatch. The terminal phase reports the outcome, including denial,
validation failure, cancellation, timeout, backend failure, and successful end.
A request denied before selection has no selected phase. On a mesh route the
selected phase names the backend in `target` and, for a remote peer, carries
`target_peer_id`: the peer's endpoint id as lowercase hex, the same encoding the
serving node's `request_received` and terminal events use for
`requested_by_node_id`. It is absent for a local or URL backend.
When the selected model descriptor is unambiguous, `required_model_channels`
lists the Mesh channel names that its backend requires.

Live transcription (`/v1/realtime` and the embedded SDK session) is not an
exchange, so no plugin receives events for it, observers included. A node
refuses new live sessions while a plugin can stop an exchange: its grant has
`admission` or `failure_policy = "required"`, or withholds a permission that the
plugin declares as required. Grants are checked when a session starts; a later
change does not end a running session.

When a mesh route has several candidates, a `deny` at the selected phase rules
out that candidate only: the host asks about the next one, with the next
`attempt` number, and the client gets the denial only if no candidate is
admitted. A required-hook failure still ends the request, even when another
plugin denies the candidate; a best-effort hook failure only marks evidence
incomplete and neither stops routing nor prevents skipping a denied candidate. A skipped candidate's response headers and annotations are not
attached to the exchange. The client sees a denial only when every candidate
denied; if a later candidate was admitted but then failed, the client sees that
failure, and the terminal event has `admission_denied: false`. `attempt_history`
lists every attempt, marking each denied one with `admission_denied: true`.

Both sides explicitly list allowed endpoints, phases, and headers. Independent
booleans control `request_body`, `effective_request_body`, `response_body`,
`admission`, `metadata`, `read_identity_bundle`, and `delegate_signing_key`.
Effective permissions are the intersection; numeric limits use the lower bound.
The resource fields are `deadline_ms` (1–30000), `max_body_bytes` (1–16 MiB),
`max_queue_bytes` (1–64 MiB), and `max_in_flight` (1–1024). Delegation uses
`signing_scopes` and `max_delegation_ttl_secs` (1–86400 when enabled).

A successful persisted owner apply refreshes grants immediately, disconnects
copies whose grants changed, and invalidates affected delegations. Committed
applies reconcile grants even after command cancellation. Startup seeds current
persisted grants and installs the manager under the same apply serialization;
an apply that began before installation resolves the current manager after
commit. Configuration
schema leaves advertise dynamic apply. Editing a file alone requires the normal
configuration reload or restart. Grants never originate from plugin config
schema or a peer manifest.

Removing a grant or a subscription deactivates it. If a still-subscribed required
declaration loses body or metadata permissions, admission fails closed without
sending a callback or side-stream payload. Operator status reports
`permissions_unavailable` until its declaration and grant agree again.
An explicit required operator subscription also fails closed when its process
failed to start, its manifest is unavailable, or it lacks a lifecycle handler.
The host retains that grant independently of the live plugin map. Adding a
required plugin through owner apply therefore blocks subscribed endpoints until
the plugin is available after restart, or the operator removes its grant.
Best-effort unavailable plugins mark evidence unavailable and preserve inference.

A required unsupported lifecycle declaration fails initialization clearly. An
optional unsupported declaration remains inactive. New plugins require the
capability when their manifest marks the contract required. Older generation-3
manifests omit the additive field and retain their existing behavior. Invalid
names, credentials in header lists, inconsistent signing permissions, and out of
range limits are rejected during validation.

## Events, decisions, and observation points

Events include `exchange_id`, `phase`, `endpoint`, `observation_point`, method,
path, optional model, sanitized headers, and permissioned parsed body data.
They also carry original/effective request byte commitments and, on
`exchange_finished`, a response byte commitment, `response_wire_commitment`. A
local observation ID distinguishes observations of the same exchange. IDs
asserted by a peer provide correlation; they are not proof of a global execution
claim.

Rust authors can call `OpenAiExchangeEvent::parse(&event)` inside the existing
raw JSON callback. The typed view preserves `request_id` (the request's own id,
kept apart from the node-internal `exchange_id`), `served_exchange_id` (on
`exchange_finished`, the exchange id of the dispatch that served, which differs
from `exchange_id` after a model re-pick; `null` when no dispatch served the
exchange, that is when it neither completed nor began a 2xx response),
`served_attempt` and `served_target_peer_id` (see Which dispatch served),
`observation_id` and the optional
boolean fields `evidence_complete` and `observer_evidence_complete`. An absent
field means unknown, rather than false. The old `evidence_completeness` string
field is retained for SDK source compatibility but is not emitted by v1 hosts.

On the typed frontend the `X-Exchange-Id` response header and the request log
carry the same `exchange_id` as these events, so a receipt keyed by the
channel's id finds the matching request. A response the node relays or
serves through admission carries `X-Exchange-Id` too: the id of the dispatch
that served, which after a model re-pick is `served_exchange_id`. When that
dispatch went to a peer it also carries `x-mesh-served-by`, whether or not the
caller named a node. `X-Exchange-Id` always replaces an upstream value, and the
request log records the same id. When a re-pick ends in an error no dispatch
served, so `served_exchange_id` is null and the caller's id, that of the last
admitted dispatch, is in `attempt_history`. `x-mesh-served-by` replaces an
upstream value only when the host names a peer; otherwise an upstream value stays
on the response paths that keep upstream headers. It names the node that
answered, not every node that ran layers of a split model, and a response without
it may still have been served remotely: its absence does not show that the
request stayed local. With `MESH_LLM_STREAM_RESUME=1` a second peer can finish an
answer after its headers are sent, so they name only the first.
The raw payload remains available for additive fields outside the typed view.

### Receipt audit evidence

On the requesting node, a remote attempt using the `receipts` trust policy
carries `receipt_audit: "pending"` at `backend_selected` when the host can
audit the attempt with its own key. At
`exchange_finished`, the host reports one of five statuses for the selected
attempt:

| Status | Meaning |
|---|---|
| `passed` | The host audited the turn, and the audit passed |
| `not_drawn` | The receipt is the peer's, bound to this request and names the model asked for. The draw did not pick the turn |
| `not_audited` | The same receipt, and the draw picked the turn. The host did not complete the audit for a reason that is not in the receipt |
| `unverified` | The receipt supports no audit of what was asked for, the response did not end whole, no verdict arrived in time, or the deferred-terminal queue reached `MAX_DEFERRED_AUDIT_TERMINALS` (256) |
| `failed` | The audit failed, or the peer owed a receipt or an answer to a challenge and gave none |

The host draws the turns it audits at the rate of `[receipts] audit_one_in`,
1 in 10 by default, after the peer has signed its receipt, and the peer can
neither predict nor influence the draw. Until a peer's drawn turns have
passed, the host draws every turn of it.
Both phases carry the same
host-generated `receipt_audit_attempt_id` and authenticated `target_peer_id`.
The field reports the local verifier's result, which peers cannot set.

When a judged attempt carried a receipt, `exchange_finished` also includes
optional, additive receipt-identity fields so audit or archival plugins can
reference the exact artifact for third-party rechecking (e.g., with
`skippy audit-receipt` / `skippy recheck-receipt --evidence`):

| Field | Meaning |
| --- | --- |
| `receipt_digest` | Lowercase hex SHA-256 of the signed receipt JSON bytes as received from the peer |
| `receipt_version` | Wire version stated by the received receipt (for example, `7`) |
| `receipt_evidence_digest` | On `failed`, lowercase hex SHA-256 of the evidence JSON file kept under `receipt-evidence/` in the node's state directory, when evidence was persisted. A plugin the operator granted `allow_receipt_evidence` can fetch the file by this digest ([Receipt evidence](README.md#receipt-evidence)) |

`exchange_finished` also says why a turn was not audited, or what this node
did to the peer on a failure, in optional, additive fields:

| Field | Meaning |
| --- | --- |
| `receipt_no_audit_reason` | On `not_audited` and `unverified`, this node's code for the reason, as listed under "No audit" in [RECEIPTS.md](../RECEIPTS.md#read-the-verdicts). A string, so a newer host can add codes |
| `receipt_peer_action` | On `failed`, what this node did to the peer: `strike` (a strike was counted and no block was due), `blocked` (this audit blocked the peer) or `not_blocked` (a block was due and this audit applied none, because it was refused or not saved; an earlier block can still hold). It is this node's own local action, not a judgement of the peer |
| `receipt_block_until_ms` | With `blocked`, when this node's block ends, in Unix milliseconds |

`receipt_no_audit_reason` is absent on `passed`, `not_drawn` and `failed`, and
when the host read no audit verdict: the selected attempt had no audit, the
response did not complete with a 2xx status, the deferred-terminal queue was
full, or no verdict arrived in time.

A block made by an audit is also published once, best effort, on the
[`routing.choice.v1` channel](README.md#peer-routing-blocks), with `until_ms`
and a reason. That notice names no exchange or audit attempt, a strike that
does not block publishes nothing, a long reason is cut, and the evidence path
and digest are in it only for a failure that blocked directly and whose
evidence was kept. Use the fields above to tie a result to its exchange.

Plugins that do not read these fields ignore them; none of them alter the
`receipt_audit` statuses or payment semantics.

A settlement plugin can record the requirement at selection and use the
terminal result when deciding whether to make the final usage payment. Match
the event to the recorded local exchange, authenticated peer, and audit
attempt ID. The intended rule is to make a gated payment after `passed` and
`not_drawn`, and to withhold it after `not_audited`, `unverified` and
`failed`. A drawn turn is paid only when its audit passed, so that neither
side gains when an audit does not run. `not_audited` is told apart from
`unverified` so that an operator can see that the host did not complete the
audit of a receipt that was fit for one. An unpaid final is a debt at the
seller, so a buyer whose audits do not run loses its sellers. The host
bounds what a peer gains from the turns that are not drawn; see
[Consequences](../design/RECEIPTS.md#consequences) for the rules and for
what they leave open. Keep the payment withheld if the verdict is absent or
arrives after settlement state has expired. A status that a plugin does not
know parses as `unverified`.
Admission and final usage have separate rules. This evidence carries no
invoice, wallet, or payment-rail data.

`exchange_finished` waits for the verdict of a drawn turn. Most audits end
in seconds. A drawn turn can wait in the host's audit queue for up to 10
minutes when the host audits many turns at once, and the event waits a
little over 11 minutes before it reports `unverified`. At most
`MAX_DEFERRED_AUDIT_TERMINALS` (256) finished exchanges may wait for deferred
verdicts at once; once that cap is reached, the host drops the verdict receiver
and reports `unverified` even for an honest pass. A turn that was not drawn
does not wait.

Final client cancellation, timeout, or transport failure takes precedence over
the admission outcome. The optional `admission_denied` and
`required_admission_failure` booleans retain the admission result separately,
including when delivery of a 403 or 503 response fails. Observer-copy loss
changes evidence completeness without changing the execution outcome.

Terminal events preserve a bounded history of up to 16 prepared dispatches,
their commitments, reported usage when available, and elapsed lifecycle time.
Truncating the history marks evidence incomplete. Usage is reported data, never
an estimate or proof of execution.

Observation points describe the host's actual seam: gateway ingress, serving
host ingress, backend dispatch, or client egress. A gateway can attest to what
it received, selected, forwarded, and emitted. It cannot infer that a remote
host performed inference merely because it forwarded a request. Typed request
serialization must be labelled as such; it is not the original HTTP entity.

The strict decision schema accepts `abstain`, `allow`, or `deny`, an optional
reason of at most 1024 bytes, bounded annotations, and bounded response headers.
There is no request rewrite field. Allow and abstain do not override core
validation or another policy's denial. Admission permission is required for a
denial before dispatch. A terminal response cannot deny completed inference.

A denied caller reads the reason as the OpenAI error `message`, with `code:
plugin_policy_denied`, on a request that entered this node from its own client:
any client of this node's API, remote ones included when `listen_all` is on.
A request a mesh peer sent keeps the host's fixed text, so a reason written for
the operator does not reach another node. So does a backend call that did not
arrive over HTTP, such as native chat. A deny with no reason keeps the fixed
text too. When several plugins deny, the answer takes the status and reason of
one of them: a 403 before a 402, then a deny with a reason, then the plugin name.
A candidate that was skipped contributes nothing to the answer.
A reason is shown to a caller, so put no secrets or internal detail in it.

The host runs hooks concurrently from a common phase start. Each hook gets
the smaller of its declared and granted `deadline_ms`. A short deadline
cannot cut another hook's time. Opening response streams starts a new phase
with the same per-plugin limits. Dispatch waits for every subscribed stream
to open or time out, including best-effort observers. A stalled observer
with a 30-second effective deadline can delay dispatch by up to 30 seconds.

Deny wins over allow. An unavailable required policy produces a stable OpenAI
503 hook error. A denial returns 403, or 402 at the plugin's request if the caller can
satisfy its gate and retry. Best-effort observer faults mark evidence incomplete
without converting successful inference into a backend failure. Circuit and
in-flight limits bound repeated failures. Backend deadlines and hook deadlines
are different causes and must remain distinguishable. Lifecycle RPCs send once;
deadline expiry or cancellation removes that call's pending response without
retrying or restarting the plugin.

Metadata permission is required for annotations or response headers. Annotation
keys are host-namespaced by plugin, at most 128 bytes, values at most 1024 bytes,
and the aggregate at most 4096 bytes. At most 16 response headers are accepted;
names are at most 128 bytes, values at most 1024 bytes, ASCII without CR/LF, and
must match the plugin's `x-plugin-<hex-encoded-plugin-id>-` namespace plus the explicit
header grant. Names containing auth, cookie, session, jwt, token, secret, or key
are excluded even if requested. Metadata cannot replace protocol
or transport headers.
Each recipient receives only its own annotation namespace; one plugin cannot
use annotations to disclose a granted body to another plugin.
The header namespace encodes the exact plugin ID's UTF-8 bytes as lowercase
hexadecimal, so punctuation or case differences cannot collide. Metadata merges
deduplicate headers and retain at most 16 names in lexical order across plugins
and dispatches. Each author's accumulated annotations remain within 4096 bytes;
discarding excess metadata marks evidence incomplete without breaking HTTP
emission.

### Why an exchange did not complete (`failure_class`)

On the `openai.exchange.v1` channel, the `terminal` envelope that the
raw-proxy (`raw_proxy`), mesh-routed (`remote_mesh`) and virtual-model
(`virtual_model`) paths publish carries an additive `failure_class` when the
exchange did not complete:
`payment_required` (a 402, including a peer's relayed one), `refused` (a
policy denial, a failed required hook, another 4xx), `upstream_error` (a 5xx,
a transport failure, a stream that ended before its body), `timeout` (a 408 or
504) or `dropped`. `status` cannot say this alone: a stream
cut after its 200 headers terminates with status 200, and so does a backend
that answers HTTP 200 with an OpenAI error envelope (a top-level non-null
`error` member), which is classed `upstream_error` while the client still
receives the body unchanged. The host inspects a body it holds whole and each
SSE data frame of a chat completion stream, so a 200 stream that carries an
error frame is classed `upstream_error` too. A JSON body relayed without
buffering (chunked, or no `Content-Length`) is inspected as it passes: the host
keeps a copy of at most 1 MiB of it and applies the same top-level non-null
`error` check after the relay has finished, so it never delays the client. On
this passthrough path a body over 1 MiB is not inspected (a response the host
reshapes, such as a Responses or Anthropic translation, is inspected up to its
larger reshape limit); an SSE stream is checked for `error` data frames and
`event: error` events only, not for an error object elsewhere in it.

On a `raw_proxy` terminal that carries a `failure_class`, or that a plugin
endpoint served, `requested_by_node_id` names the asking mesh node (lowercase
hex, the encoding `serving_provenance.requested_by_node_id` uses), so a plugin
can tell who was refused, failed or served; neither has serving provenance to
carry it. It is absent for a request that did not come over the mesh, and for a
host-served success, which states it inside `serving_provenance`.

On a `raw_proxy` terminal for an exchange that a plugin endpoint served with a 2xx
response (an openai-endpoint backend such as Ollama, vLLM or LM Studio, or
any other plugin-served model), the optional `served_by_plugin` names the
plugin whose inference endpoint served it, so an evidence plugin can skip its
own by name and seal every other plugin-served model. An exchange the host
classed as failed never carries it. It is attribution, not proof of inference: it
names the endpoint the host routed the exchange to and saw end in a 2xx it did
not class as failed, and the host does not inspect every body (see above). A
consumer that must assert successful inference validates completion itself. The
response digests identify the response content and let it bind that validation
to this exchange, but they do not establish completion: a buffered body that
parses as JSON, `{"error":null}` included, gets a digest, unless it holds an
integer outside the safe range (magnitude above 2^53 - 1), which the canonicalization
refuses, so such a body gets none. Floats are stringified before hashing, so
`{"v":0.7}` and `{"v":"0.7"}` share a digest: a match does not prove identical
JSON types. It is additive:
older plugins ignore the key, and a host that predates it omits it, so its
absence says nothing about who served. The terminal carries no
`serving_provenance` on this path (the model is the provider's statement, not
checked by the host), and
`usage` is attached only when the backend reported it, never as zeros.

On those three paths an absent `failure_class` means the host saw no failure
(a failure it does not inspect for, such as the unbuffered error body above, is
not reported). The
`typed_frontend` path does not set the field, so there its absence says
nothing; the lifecycle service's `exchange_finished` callbacks do not carry
it. Other phases never carry it, so existing consumers read what they read
before.

### Virtual models and the calls they make (`parent_exchange_id`)

A request for a plugin's virtual model is one exchange on the
`openai.exchange.v1` channel, with `dispatch_path` `virtual_model`: one
`effective_request` when the host hands it to the plugin, and one `terminal`
when the client has its reply or has gone (`failure_class` `dropped`). A
request the host refuses at this step, such as one with an `x-mesh-target`
header, has both events too; one refused earlier, by admission control or a
request hook, has neither. `model` is the virtual
model's id. The terminal carries `status`, `failure_class`, `request_digest`,
the digests of the reply the client received, and `usage` when the plugin
reported it, also for a turn that failed. It carries no `serving_provenance`: no model ran in this exchange.
Its `usage` is the plugin's own figure, and the nested terminals carry theirs, so
adding up every terminal's `usage` counts the same tokens twice.

The digests follow the rules of any other exchange. A buffered reply digests
the chat completion the plugin answered with, and a streamed one the message
assembled from the chat chunks, whichever API the client called. The progress
lines a chat client receives as `reasoning_content` are part of that message.
The answer's own `reasoning_content` counts in a Responses or Messages stream,
and not in a chat stream, which does not send it.
A Responses stream is digested from the events the client received, put in the
same chat form. A reply the host wrote itself has no digest. That includes the
error a Responses client gets, streamed or not, in place of an answer its request
did not allow, such as a call to a tool outside `allowed_tools`: the terminal then
says `upstream_error`. `status` is the one the client received, so it is 200 for
any stream, also when the plugin answered with another 2xx.

Each model call the plugin makes through the host to answer the request is an
exchange of its own, with its own `exchange_id` and the events any client's call
would have. A call the host refuses before it picks a route (no capacity, an
unknown model, a pinned peer that has left) has no events. Both envelopes of a
nested exchange also carry `parent_exchange_id`, the `exchange_id` of the
virtual-model exchange, so a plugin can join an answer to the calls behind it.
Delivery on the channel is best effort, for the parent's events too: a
subscriber can receive a `parent_exchange_id` whose own events it never got,
and the host does not replay them.

The host looks up the plugin's route once, when it takes the request.
Withdrawing a virtual model affects later requests; one already taken may still
reach the plugin.

The host sets the parent from its own record of the running turn, and no
header or body field can set it. The plugin's callback echoes the invocation id
the host gave the turn, which keeps two turns running at once apart. These have
no parent:

- a call from a plugin whose SDK does not echo the id
  (`invocation_callbacks.v1`); the host does not guess;
- a call made more than five minutes after the host stopped waiting for the turn;
- `typed_frontend` envelopes, which have their own `exchange_id`;
- a call whose turn began while no plugin was subscribed to the channel;
- a call the plugin timed out before the host had read it;
- any call from a turn the passive or bootstrap proxy answered, which publishes
  no exchange events.

A host that predates this publishes no event for the virtual-model request, and
its nested calls look like any client's.

### Which dispatch served

A same-model peer failover tries several peers under one `exchange_id`: each
attempt's `backend_selected` callback carries its own `attempt` number (and the
peer's `target_peer_id`), but they share the exchange id. `exchange_finished`
therefore names the dispatch that served in `served_exchange_id`,
`served_attempt` and `served_target_peer_id`, so a plugin can match its own
per-attempt record to the attempt that served and tell it from a failed earlier
one. A dispatch served when the exchange completed or a 2xx response had begun
reaching the client; otherwise the three fields are `null`. They do not depend on
the `attempt_history` cap. A model re-pick has its own `exchange_id`, which
`served_exchange_id` names. `attempt` is 1-based on mesh routes and `0` on the
typed frontend.

### Client nonce

`x-capsule-client-nonce` names one logical request. When the node reads the
request headers, it keeps the nonce if it received exactly one valid UUIDv4.
Otherwise it mints a nonce and adds `x-capsule-nonce-origin: frontend`. The node
also preserves a valid origin marker from an admitted peer. The nonce and its
origin travel with the request from then on, without another header lookup.

A plugin with permission to read these headers finds them in the top-level
`headers` map of each lifecycle callback, including `exchange_finished`.
The separate `openai.exchange.v1` channel envelope omits request headers.

**Trusting the origin.** The marker says that a node minted the nonce. A node
believes it only from a peer that it admitted to the mesh, on a request that came
over the mesh connection, which proves which node sent it. The marker counts if
it appears once, says `frontend`, and comes with one valid nonce. Any other
marker is dropped: a client's, and one from a caller that reached the mesh
endpoint without joining. The marker is what that peer reports, not proof that it
is true.

What each path does, and the test that shows it. The node puts the headers on at
the client's own connection, so a path without a row, such as a URL backend's
response, gets them the same way.

| Path | Nonce | Test |
|---|---|---|
| Response this node builds itself: `/v1/models`, an invalid request, an unknown model, a plugin's refusal, an oversized backend error, a virtual model's answer, a WebSocket upgrade | On the response | `every_locally_built_response_repeats_the_clients_nonce_and_request_id` |
| Response relayed from a backend: chat, completions, Responses, and Messages, whole or streamed, and errors, with or without a body | On the response, whatever the backend sent or left out | `every_relayed_response_carries_the_clients_nonce_whatever_the_backend_says` |
| Response whose backend dies while it answers, or gives an answer that can't be used | On the response, and in the final callback, which a `/v1/messages` request doesn't have | `a_response_that_ends_early_keeps_the_requests_nonce` |
| No usable nonce from the client | Minted, and marked on the response | `a_nonce_this_node_minted_comes_back_marked_as_minted`, `a_nonce_that_is_not_one_uuidv4_is_replaced_and_never_repeated` |
| Retry on another target or peer | The same nonce on every attempt | `a_retry_on_another_target_sends_the_same_nonce`, `a_paid_exchange_keeps_its_nonce_on_every_host_it_tries` |
| Request rewritten for its backend | The same nonce | `a_rewritten_request_keeps_the_nonce_it_came_with` |
| Request a peer serves | The same nonce and origin in both nodes' callbacks, `exchange_finished` included | `a_free_exchange_has_one_nonce_on_both_nodes_and_for_the_client` |
| Request a payment plugin refuses or lets through | The same nonce in both nodes' callbacks | `a_paid_exchange_keeps_its_nonce_on_every_host_it_tries` |
| Forged, repeated, or malformed origin marker, or one from a caller that never joined | Ignored | `a_peers_marker_counts_only_when_it_is_unambiguous` |
| Client that leaves during a stream | The same nonce in both nodes' final callbacks | `a_free_exchange_has_one_nonce_on_both_nodes_and_for_the_client` |
| Model call a virtual model makes, such as mixture of agents | The outer request's nonce and origin | `every_nested_call_carries_the_outer_requests_nonce` |
| `/v1/realtime` WebSocket upgrade after a 103 Early Hints response | The 101 response carries the same nonce and origin | `realtime_upgrade_keeps_the_nonce_after_early_hints` |
| Turn on a `/v1/responses` WebSocket | The nonce and origin of the handshake | `every_turn_sends_the_handshakes_nonce_and_origin` |
| Console chat (`/api/chat`) | The browser's nonce, or one the OpenAI port mints | `browser_chat_keeps_the_origin_of_the_nonce` |

These have no nonce, or one of their own:

- a connection refused before its head is read, or whose head can't be parsed:
  the response has none;
- an error the console's own server answers `/api/chat` with, for example because
  it can't reach the OpenAI port: the response has none;
- a virtual model's call that names no running turn, because the plugin's SDK
  doesn't echo the invocation id (`invocation_callbacks.v1`), or because it came
  more than five minutes after the turn ended: it gets its own;
- a request in which a model asks a peer for help with an image caption, a
  transcript, or a second opinion: the peer mints its own, so its plugins can't
  link the call to the client's request.

A v0.81.0 node already forwards the marker, so its requests keep their origin
here. It drops the marker on requests it receives, and reports a nonce that
another node minted as the client's. The nonce itself is the same on both nodes.

### Client-marked pairs (`x-mesh-twin-bracket`)

The host still validates the `x-mesh-twin-bracket` request header (1 to 128
characters of `[A-Za-z0-9._:-]` after trimming spaces and tabs; a malformed value
or a repeated header gets `400`), strips it before forwarding to a peer, and
advertises `capabilities.twin_bracket` on `GET /api/status` and
`GET /api/runtime`. It no longer copies the value into the `openai.exchange.v1`
events: the channel envelope carries no payload-specific fields (it formerly had
`twin_bracket_id`, `capsule_id`, `capsule_id_provenance`, `nonce` and
`nonce_source`).

## Exact bytes and bounded side streams

[Wire byte commitments](openai-wire-byte-transcripts.md) define exact SHA-256
coverage and published test vectors. Original request bytes precede parsing;
effective request bytes are the entity sent to the chosen backend. Response
bytes are observed at final emission. JSON whitespace and SSE fields, newlines,
event delimiters, and `[DONE]` are included. HTTP transfer chunk framing,
headers, and trailers are excluded. Transport fragmentation does not alter the
commitment. A digest does not prove delivery to the peer.

`emission_boundary` is `socket_write_accept` for raw ingress and
`http_body_poll` for the typed frontend. The latter commits bytes handed to the
HTTP transport; it does not establish a socket-accepted prefix or client
receipt. Gateway egress remains the final boundary for routed client traffic.

Small granted parsed bodies may accompany the control event up to 64 KiB.
Exact bodies travel through the existing authenticated `OpenStream` side
channel, with a UUID stream ID, exchange correlation metadata, raw-byte mode,
and `bidirectional=true`. The purpose metadata identifies original request,
effective request, or response. The receiver authenticates the supplied token
before consuming payload bytes. `receipt_protocol="sha256-v1"` requires one
bounded newline JSON receipt `{ "sha256": "<lowercase hex>", "byte_count": N }`
after EOF. The receiver stores its independent digest before acknowledging.
The host verifies the receipt, which prevents terminal control delivery from
racing ahead of receipt storage.

Request admission may await a bounded exact body copy. Response observation is
an ordered, bounded asynchronous copy; queue pressure never stalls inference
streaming. Overflow, disconnect, revocation, timeout, and cancellation abandon
the copy and explicitly mark it incomplete. A response observer hashes
incrementally; it need not buffer the response. Prefix commitments preserve the
observed digest and length when termination is abnormal.

Execution outcome and evidence completeness are separate facts. Successful
inference can have incomplete observer evidence. Missing optional identity is
expected absence, not an internal hook fault. Client cancellation stops local
work and attempts downstream cancellation; it does not establish that a remote
backend acknowledged an abort. Terminal evidence reports the available local
observation rather than inventing that assurance.

## Public software identity and scoped delegation

Authenticated private RPC methods `ReadIdentityBundle` and
`DelegatePluginSigningKey` require their distinct host grants. The public bundle
contains node endpoint identity, signed ownership evidence and status, owner
public signing key, host version, optional release attestation and verification
summary, installed plugin artifact metadata/hash, and current delegation state.
It contains no private keys, unlock material, or arbitrary signing endpoint.
Artifact status is separate from node ownership status. A changed or missing
executable disables signing and revokes existing delegations; an authorized
bundle reader can still inspect its actual digest/status and revoked IDs.
Owner unlocking and delegation renewal occur during setup, outside inference
callbacks; callbacks cannot trigger interactive key access or renewal.
While a plugin has an active lifecycle callback, its authenticated
`DelegatePluginSigningKey` RPC is rejected before artifact hashing and checked
again before issuance. Another plugin's active callback does not block its
setup RPCs. `ReadIdentityBundle` remains independently permissioned and uses
the bounded asynchronous service path.

A delegation request contains only `lifetime_ms`, `signing_public_key`, and
`scope`; unknown fields are rejected. The only registered scope is
`mesh.openai.exchange.evidence.sign.v1`. The host binds claims to its installed
plugin ID, executable SHA-256 captured at launch and checked against the current
file, registered Ed25519 key, current verified owner/node certificate, and expiry.
The host chooses a UUID delegation ID. Requests require at least one second of
lifetime. Matching active certificates are reused until their remaining lifetime
enters the smaller of 30 seconds or half the requested lifetime. Reuse preserves
the requested lifetime bound and all current identity/artifact/key/scope bindings.
Fresh owner signatures, including key rotation, are limited to one per second
and five per rolling minute per plugin; registry capacity is checked before
signing. This limit is independent of certificate expiry and pruning.
All identity RPCs are admitted before filesystem work, with one active call
and thirty calls per rolling minute per plugin. Artifact inspection accepts
regular files up to 256 MiB. Hashing has a size-scaled deadline capped at
17 seconds, following a one-second metadata deadline. The whole service has
a 20-second execution deadline; registry admission waits at most 250 ms.
A transient inspection timeout requires retry and preserves existing
delegations. Identity work runs separately from the
serial plugin mesh-event forwarder.
Maximum lifetime is the smaller of the
operator grant, 24 hours, and the ownership certificate's remaining lifetime.
Plugins cannot submit an arbitrary owner ID, certificate, artifact claim, or
message to sign.

Version-1 delegation signatures cover the ASCII domain prefix
`mesh-llm-plugin-signing-delegation-v1:` followed by UTF-8 JSON in the declared
Rust DTO field order. JSON string escaping follows `serde_json`; this is a fixed
schema encoding, not general JSON canonicalization. Keys, digests, and
signatures use lowercase hexadecimal. Owner IDs are lowercase hexadecimal
SHA-256 of the 32 raw Ed25519 owner verification-key bytes. Verifiers must check the domain, version,
registered scope, owner signature, ownership certificate, expected node,
expected installed artifact/key, validity window, and applicable revocations.
Trust expectations come from the verifier's policy, not the supplied claim.

`missing`, `unverified`, `verified`, `expired`, `revoked`, and `invalid` remain
distinct. Local revocation covers changed grants, keys/artifacts, owner/node or
certificate bindings. Revocation tombstones are scoped to the current plugin
manager; restart continuity requires durable inputs from the verifier policy.
Offline verification requires current revocation inputs from its trust policy.
The contract does not promise a universal revocation
feed. Release provenance, software ownership, and execution evidence are
independent assurance axes. Owner delegation does not establish hardware
attestation, remote execution, or confidential inference; hardware delegation
is not a supported scope in v1.

## Exemplar and privacy

The [Rust exemplar](../../crates/mesh-llm-plugin/examples/README.md) uses the real
plugin server, authenticated side streams, and host-private lifecycle service.
`just package-openai-exchange-exemplar` creates an installable archive. Observe
mode requests metadata only; admission and body modes are explicit options.
The exemplar's `--identity-probe` flag separately exposes an MCP setup diagnostic;
the lifecycle callbacks themselves remain private and are never MCP tools.
Run `just test-openai-exchange-conformance` to package the exemplar and execute
the installed HTTP, QUIC, prepared-dispatch, typed-router, and identity tests.
These tests use `--ignored` in ordinary unit runs and fail if their package is
missing.

Body access exposes prompts and generated content to a separately installed
process. Grant only the phases and body variants that its policy requires.
An event-log option in the exemplar writes the permissioned event content to a
local file; operators control that path and retention. Digests are stable
content identifiers and can permit guessing low-entropy content; they provide
integrity, not confidentiality or anonymization. Public identity is software
provenance evidence, not a privacy guarantee.
