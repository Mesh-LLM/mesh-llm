# Inference evidence: what the host can and cannot show

MeshLLM reports facts about an inference exchange to plugins, and can audit the
receipts a serving peer signs. Neither is proof that an answer is correct, and
no part of the host detects every way a node can cheat. This document states
what each host fact shows and does not show, on `main`. A release can lack parts
of it.

What a plugin then builds from these facts (signed records, the ledger,
witnesses, the twin referee, adjudication and the console views) is stated in
[evidence guarantees](https://github.com/Mesh-LLM/capsules-plugin/blob/main/docs/EVIDENCE-GUARANTEES.md)
of the capsules plugin, together with the host and plugin versions it supports.

## Events about an exchange

There are two surfaces. Neither signs its events.

| Surface | Access | Delivery |
|---|---|---|
| `openai.exchange.v1` mesh channel | a plugin that subscribes | best effort: a publish that fails is only logged |
| [Exchange lifecycle callbacks](openai-exchange-lifecycle.md) | an operator grant and a plugin process the host launched | the terminal can report incomplete evidence, apart from the execution outcome |

### What the fields show

| Fact | Shows | Does not show |
|---|---|---|
| `request_digest`, `response_digest` (channel) | SHA-256 of the request and response bodies as canonical JSON, floats turned into strings; a streamed response is the one the host assembled from its chunks. For a non-streamed Anthropic request, and a successful non-streamed Responses one, the body hashed is the one before translation, not the one the client received; an error answered to a Responses request isn't translated, and is hashed as the client received it | the wire bytes, JSON types (`0.7` and `"0.7"` match), completion, or delivery. A body with an integer beyond 2^53 - 1 has no digest |
| `tool_calls_digest`, `reasoning_digest` (channel) | the same hash of a JSON array of only the tool calls, or only the reasoning texts, the model emitted | anything else in the response; absent when the model emitted none |
| [Wire commitments](openai-wire-byte-transcripts.md) (lifecycle) | SHA-256 of the exact bytes at the named observation point | that the other end received them |
| `serving_provenance` of a host-served exchange | what this node says it loaded and runs on | anything a lying node cannot write. `weights_digest` is the node's own hash of a file, so it can catch an honest node's swapped file, not a node that reports a file it did not load. `model_identity_hash` hashes the model's reference string, not its bytes |
| `serving_provenance` of a `remote_mesh` exchange | the peer that delivered the answer, and that peer's own statement of its weights digest and model reference | that the peer ran that model, or ran anything |
| `served_by_plugin` | the plugin endpoint the host routed to | that inference happened there |
| `served_exchange_id`, `served_attempt`, `served_target_peer_id` | the latest admitted dispatch of an exchange that completed or began a 2xx response | that this target computed the answer |
| `usage` | the counts the backend reported | execution or an independent count |
| `requested_by_node_id` | the mesh node whose request reached this one | the person or application behind it |

The channel is built in
[openai_exchange.rs](../../crates/mesh-llm-host-runtime/src/plugin/openai_exchange.rs)
and the lifecycle in
[exchange_lifecycle.rs](../../crates/mesh-llm-host-runtime/src/plugin/exchange_lifecycle.rs).

A plugin can also ask the host for a
[delegation](openai-exchange-lifecycle.md#public-software-identity-and-scoped-delegation)
that binds its binary hash and a signing key to the node. That identifies
software and delegation, not execution or hardware.

## Receipts and receipt audit

[Receipts](../RECEIPTS.md) are off unless configured. The protocol, the threat
model and the measurements are in the
[Skippy design](https://github.com/Mesh-LLM/skippy/blob/main/docs/design/RECEIPTS.md);
the audit, its rates, backends and penalties are in
[design/RECEIPTS.md](../design/RECEIPTS.md). The audit is implemented in
[receipt_audit](../../crates/mesh-llm-host-runtime/src/network/receipt_audit.rs)
([#2665](https://github.com/Mesh-LLM/mesh-llm/pull/2665)).

**Signed.** When a request carries a client key, the serving node binds the
receipt to it and signs, with its node key, the receipt id and model name, the
token ids of the turn, each stage's layer range, commitment, backend and cache
types, the client's key, and the runtime, sampler and node key. The node's
audit supplies such a key. **Not signed:** a time, the requester's node, the
request or response text, usage, price or mesh. The node does not check the
parent turn a client names.

**Audited.** The requesting node checks that the receipt is there, is the
peer's, decodes, and names the request and model. It draws a sample of turns
and checks a sample of layers, positions and sampled tokens of each. A turn a
plugin waits on is always drawn until the peer is proven for that model.

**A pass** is a statement about the picked layers, positions and tokens of one
turn. It does not cover what was not picked, most of a cached prefix, a change
within the measured rounding tolerances, the system prompt and history, or
privacy. The response check is skipped for some requests, such as those with
active tools; the prompt check, separately, for a last user message that is not
one plain ASCII text. Such a turn can still pass. See
[The response check](../design/RECEIPTS.md#the-response-check) and
[What a pass proves](https://github.com/Mesh-LLM/skippy/blob/main/docs/RECEIPTS.md#what-a-pass-proves).

**What a plugin is told.** A plugin sees a verdict only when the request's trust
policy requires receipts
([Receipt audit evidence](openai-exchange-lifecycle.md#receipt-audit-evidence)).

| `receipt_audit` | Meaning |
|---|---|
| `passed` | the drawn turn passed its audit |
| `not_drawn` | the receipt is usable and the turn was not drawn; nothing was checked about the computation |
| `not_audited` | the turn was drawn and this node did not complete the audit |
| `unverified` | no audit of what was asked for was possible, or no verdict reached the event in time, even if the audit would pass |
| `failed` | a defect that the peer signed, which anyone can recheck where the evidence was kept ([with limits](README.md#receipt-evidence)), **or** a strike for something only this node saw, such as a missing answer |

`failed` is not proof of cheating: an honest node whose own defaults change the
sampler or add stop strings can fail too
([Effects on honest serving nodes](../design/RECEIPTS.md#effects-on-honest-serving-nodes)).

The receipt audit has no `inconclusive` verdict: `not_audited` and `unverified`
are its "no answer either way". The status is not the penalty. A signed defect
blocks the peer at once and strikes block it when they add up; some turns with
no verdict count against the peer's standing for the `receipts` trust tier; and
a block can fail to be saved. `receipt_peer_action` says what was done on a
failure. A block is local and not gossiped, and a failed audit does not withhold
a payment in the host.

**Behavioural audits are proposed.** Scoring answers against reference weights,
with thresholds calibrated across backends to allow for drift, false alarms
published as k of n, and `corroborated`, `inconclusive` or `contradicted`
verdicts, is the draft
[inference audit conformance bar](../specs/inference-audit-conformance.md). The
host does not implement it.

## Split serving: who signs and who can be blamed

| Where the stages run | Who signs | Advertises receipts |
|---|---|---|
| one node | that node | yes, when receipts are on and it records every turn of a public chat model on a backend that can be audited |
| split, all stages on the coordinator | the coordinator (stage 0) | yes, when receipts are on, every stage records every turn and the model is a public one |
| split with a stage on another node | the coordinator only | no |

Later stages sign nothing, and a receipt names no peer for a layer range. So a
receipt cannot show which node of a split computed which layers, or blame one.
With a remote stage, nothing confirms that the stage records its part, and the
coordinator's own clients' turns are not audited. A node in the mesh under a
membership-only identity issues no receipts.

## Refusals and missing answers

A serving node signs its "cannot open" answer to an audit challenge. The node's
audit does not check that signature: a refusal, signed or not, is judged by its
status, and can count as a strike. The host has no signed refusal for a request
for a record. Recorded absence and signed refusals of evidence requests are
plugin behaviour.

[Peer evidence](README.md#peer-evidence) is not inference evidence: it lets a
local verifier plugin decide which providers a node routes to.

## Payments

The host has no authorized, delivered or settled payment state.

| Question | What the host has | What it is not |
|---|---|---|
| Was payment authorized? | an admission allow or deny, and, where the operator configures it, [approval of bound operations](README.md#approving-bound-operations) before they are dispatched | an authorization or hold of funds, or a check of payments made any other way |
| Was the answer delivered? | response commitments and whether bytes were emitted | the client's receipt of them |
| Was it settled? | nothing | |

`failure_class: payment_required` says that a 402 happened. Settlement events
are the payment plugin's own statements, which the host relays to local
plugins.

## Open work

Closing the documentation task,
[#1965](https://github.com/Mesh-LLM/mesh-llm/issues/1965), does not complete the
evidence roadmap:

- [#1233](https://github.com/Mesh-LLM/mesh-llm/issues/1233): proof of inference
  and model-serving attestation (exploration).
- [#1332](https://github.com/Mesh-LLM/mesh-llm/issues/1332): qualifying the
  capsules plugin.
- [#1609](https://github.com/Mesh-LLM/mesh-llm/issues/1609): the client nonce
  lifecycle.
- [#2264](https://github.com/Mesh-LLM/mesh-llm/issues/2264): response-commitment
  parity on routed and streamed exchanges, not yet verified.

[Request trust tiers](../design/TRUST_TIERS.md) beyond `any` and `receipts` are
proposed, not built.
