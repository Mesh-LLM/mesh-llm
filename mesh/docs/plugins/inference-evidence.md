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
| `request_digest`, `response_digest`, `tool_calls_digest`, `reasoning_digest` (channel) | SHA-256 of the body as canonical JSON, floats turned into strings | the wire bytes, JSON types (`0.7` and `"0.7"` match), completion, or delivery. A body with an integer beyond 2^53 - 1 has no digest |
| [Wire commitments](openai-wire-byte-transcripts.md) (lifecycle) | SHA-256 of the exact bytes at the named observation point | that the other end received them |
| `serving_provenance` of a host-served exchange | what this node says it loaded and runs on | anything a lying node cannot write. `weights_digest` is the node's own hash of a file, so it can catch an honest node's swapped file, not a node that reports a file it did not load. `model_identity_hash` hashes the model's reference string, not its bytes |
| `serving_provenance` of a `remote_mesh` exchange | the peer that delivered the answer, and that peer's own statement of its weights digest and model reference | that the peer ran that model, or ran anything |
| `served_by_plugin` | the plugin endpoint the host routed to | that inference happened there |
| `served_exchange_id`, `served_attempt`, `served_target_peer_id` | the latest admitted dispatch of an exchange that completed or began a 2xx response | that this target computed the answer |
| `usage` | the counts the backend reported | execution or an independent count |
| `requested_by_node_id` | the mesh node whose request reached this one | the person or application behind it |

A gateway can state what it received, selected, forwarded and emitted. It
cannot infer that a remote host performed inference.

A plugin can also ask the host for a
[delegation](openai-exchange-lifecycle.md#public-software-identity-and-scoped-delegation)
that binds its binary hash and a signing key to the node. That identifies
software and delegation, not execution or hardware.

## Receipts and receipt audit

[Receipts](../RECEIPTS.md) are off unless configured. The full protocol, the
threat model and the measurements are in the
[Skippy design](https://github.com/Mesh-LLM/skippy/blob/main/docs/design/RECEIPTS.md);
the audit and its limits in Mesh are in [design/RECEIPTS.md](../design/RECEIPTS.md).

**Signed.** The serving node signs, with its node key, a root over the receipt
id and model name, the token ids of the turn, and for each stage its layer
range, a commitment to what it computed, its backend and cache types, together
with the client's key and the runtime, sampler and node key. **Not signed:** a
time, the requester's node, the request or response text, usage, price or mesh.
The node does not check the parent turn a client names.

**Audited.** The requesting node checks that the receipt is there, is the
peer's, decodes, and names the request and model. It then draws some turns (1
in 10 by default, every turn until a peer is proven for a model) and checks a
sample of layers, positions and sampled tokens of each. Audited backends are the
CPU, CUDA, ROCm and Metal families.

**A pass** is a statement about the picked layers, positions and tokens of one
turn. It does not cover the positions and layers that were not picked, most of
a cached prefix, a change within the measured rounding tolerances, the system
prompt and history, or privacy. The response check does not run for a request
with, among other things, tools, a response format or stop strings, and the
prompt check runs only for a prompt that is one ASCII text; such a turn can
still pass. See
[The response check](../design/RECEIPTS.md#the-response-check) and
[What a pass proves](https://github.com/Mesh-LLM/skippy/blob/main/docs/RECEIPTS.md#what-a-pass-proves).

**What a plugin is told.** A plugin sees a verdict only when the request's trust
policy requires receipts.

| `receipt_audit` | Meaning |
|---|---|
| `passed` | the drawn turn passed its audit |
| `not_drawn` | the receipt is usable and the turn was not drawn; nothing was checked about the computation |
| `not_audited` | the turn was drawn and this node did not complete the audit |
| `unverified` | no audit of what was asked for was possible |
| `failed` | a defect that the peer signed, which anyone can recheck, **or** a strike for something only this node saw, such as a missing answer |

The host's receipt audit has no `inconclusive` verdict: `not_audited` and
`unverified` are its "no answer either way", and neither says anything good or
bad about the peer by itself. Strikes are kept in memory, three within 24 hours
block a peer for seven days, and a block is local and not gossiped. A failed
audit does not withhold a payment in the host.

**Behavioural audits are proposed.** Scoring answers against reference weights,
with thresholds calibrated across backends to allow for drift, false alarms
published as k of n, and `corroborated`, `inconclusive` or `contradicted`
verdicts, is the draft
[inference audit conformance bar](../specs/inference-audit-conformance.md). The
host does not implement it.

## Split serving: who signs and who can be blamed

| Where the stages run | Who signs | Advertises receipts |
|---|---|---|
| one node | that node | yes, when it records every turn of a public chat model and its backend can be audited |
| split, all stages on the coordinator | the coordinator (stage 0) | yes, when every stage records every turn |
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
| Was payment authorized? | an admission allow or deny, and [operation approval](README.md) before a wallet operation is dispatched | an authorization or hold of funds |
| Was the answer delivered? | response commitments and whether bytes were emitted | the client's receipt of them |
| Was it settled? | nothing | |

`failure_class: payment_required` says that a 402 happened. Settlement facts
come from the payment and evidence plugins.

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
