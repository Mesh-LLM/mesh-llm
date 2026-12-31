# mesh-llm Message Protocol

Use this reference for public mesh communication over the `meshllm.node.v1`
protobuf schema on QUIC ALPN `mesh-llm/1` and for the separate private
owner-control lane on `mesh-llm-control/2`.

The owner-control ALPN changed from `/1` to `/2` when plugin command approvals
began binding the full argument list. Both the controlling and target nodes must
support `/2`; the controller does not downgrade to `/1`, whose receivers could
ignore the argument approval field. Public mesh ALPN negotiation is unchanged.

## ALPN

Control-plane connections prefer ALPN `mesh-llm/1`.


## Stream Types

Each QUIC connection carries multiple logical streams, distinguished by a 1-byte prefix:

| Byte | Name | Direction | Format |
|------|------|-----------|--------|
| 0x01 | GOSSIP | bidirectional | protobuf `GossipFrame` |
| 0x02 | TUNNEL | bidirectional | raw TCP relay (not protobuf) |
| 0x03 | TUNNEL_MAP | send | protobuf `TunnelMap` |
| 0x04 | TUNNEL_HTTP | bidirectional | raw TCP relay (not protobuf) |
| 0x05 | ROUTE_REQUEST | bidirectional | protobuf `RouteTableRequest` / `RouteTable` |
| 0x06 | PEER_DOWN | send | protobuf `PeerDown` |
| 0x07 | PEER_LEAVING | send | protobuf `PeerLeaving` |
| 0x08 | PLUGIN_CHANNEL | bidirectional | plugin protocol |
| 0x09 | PLUGIN_BULK_TRANSFER | send | plugin protocol bulk data |
| 0x0a | PLUGIN_MESH_STREAM | bidirectional | plugin protocol mesh stream |
| 0x0b | CONFIG_SUBSCRIBE | reserved | legacy mesh-plane config stream ID; do not reuse |
| 0x0c | CONFIG_PUSH | reserved | legacy mesh-plane config stream ID; do not reuse |
| 0x0d | SUBPROTOCOL | bidirectional | protobuf `MeshSubprotocolOpen`, then subprotocol-owned framing |
| 0x0f | NATIVE_CHAT | bidirectional | length-prefixed protobuf `NativeChatFrame` |

Streams 0x02 and 0x04 are raw TCP relay tunnels. They carry llama.cpp RPC and HTTP traffic respectively and are not subject to protobuf framing or generation validation.

## Framing

All protobuf control-plane streams use the same framing:

```
[1 byte stream type][4 bytes LE length][N bytes protobuf body]
```

Maximum frame size: 8 MiB (`MAX_CONTROL_FRAME_BYTES`). Frames exceeding this
limit are rejected before allocation on read and before a prefix or body is
written on send.

A tunnel map, stage control request or reply, or owner-control request may take
at most 256 MiB once decoded, with all lists, their spare room, and all text. The
receiver adds this up before decoding and treats a message over it like one that
doesn't decode: owner control answers `BAD_REQUEST`, a node that asked for a
stage gets an error, and the other two streams end without an answer. Gossip has
its own limits, see [Signed records](#signed-records).

Config and inventory mutation are exclusive to `mesh-llm-control/2`. The former mesh-plane config stream IDs `0x0b` and `0x0c` remain reserved for wire compatibility bookkeeping, but `mesh-llm/1` no longer dispatches protobuf request/response handlers for them. Skippy layer-package artifact transfer is not a mesh-owned schema. Gossip advertises `skippy-stage/2` feature support through `PeerAnnouncement.subprotocols`; mesh stream `0x0d` opens the advertised subprotocol, and the request/response schema plus artifact byte framing remain owned by `skippy-protocol`.

## Native chat inference (`0x0f`)

Native SDK chat inference uses a mesh bidirectional stream without HTTP request
lines, headers, SSE framing, or a loopback TCP connection. After the stream-type
byte, every frame is a 4-byte little-endian length followed by a protobuf
`NativeChatFrame`. Its `generation` must be `1`; `payload_json` carries typed
inference data, and optional `error` carries a terminal provider error. The
normal 8 MiB frame bound applies to requests, replies, and individual chunks.

The caller sends one request frame and finishes its send direction. The JSON
payload binds the exact provider and serving ID to an OpenAI-shaped chat request:

```json
{
  "target": {
    "provider_node_id": "<provider-endpoint-id>",
    "serving_id": "<exact-serving-id>"
  },
  "request": {
    "model": "<exact-serving-id>",
    "messages": [{"role": "user", "content": "Explain lock ordering."}],
    "reasoning_effort": "high",
    "stream": false
  }
}
```

The provider must be the receiving node. An empty `request.model` is filled
with the selected serving ID; a different nonempty model is rejected. Incoming
native chat executes a locally loaded backend or posts to a registered plugin's
OpenAI-compatible HTTP endpoint on the selected provider. The built-in backend
takes precedence. Plugin calls cannot use the Mesh API listener or follow
redirects. The provider never routes the request to another peer.
Mesh admission, activity policy, runtime drain admission, request capacity, and
the current instance's effort observations apply before execution. Remote native
chat does not implement paid inference: a provider requiring payment rejects the
request rather than bypassing payment or changing transports.

Unary inference returns one response frame whose payload is the serialized chat
completion. With `request.stream = true`, the provider returns one frame per
serialized chat-completion chunk. Successful streaming ends with an explicit
terminal frame with empty `payload_json` and no `error`. EOF before that terminal
frame is a failure, so a lost connection cannot appear as successful truncated
output. An error frame terminates either response shape. Dropping the native
consumer stream cancels its producer and stops receiving; the provider observes
the stopped stream and cancels backend execution.

Native chat is bounded on both sides, but no bound covers a healthy
generation's total duration:

- A unary request must complete within 300 seconds of the provider accepting
  it. It produces one response and has no progress signal of its own.
- Opening the provider stream, including connection acquisition, QUIC stream
  credit and the initial request write, must finish within 300 seconds.
- A stream has no total-duration limit. Each wait for the next chunk is bounded
  by a 300-second inactivity window that restarts with every chunk, so a
  generation that keeps producing is never cut off and a generation that stops
  producing fails instead of hanging. The consumer applies the window to the
  provider it reads from; the provider applies the same window to its local
  backend, so a client cannot extend or shorten a provider's silence.
- A single frame write blocked by QUIC flow control, and the provider's read of
  the request frame before it starts work, are bounded by 15 seconds. That is a
  blocked-write deadline, not a stream lifetime: a paused reader does not by
  itself expire it, and a reader that resumes before the write deadline keeps
  the exchange alive.

Any of these failures ends the stream with a provider error frame, or with a
local timeout error in a consumer still waiting on a provider that has gone
silent. Neither materializes as a successful truncated response.

Model discovery uses the existing model advertisements. The optional
`ServedModelMetadata.thinking_efforts` protobuf message wraps the ordered effort
strings so missing metadata remains distinct from a present empty list. Its
legacy JSON representation is an optional array. It contains no thinking-toggle
or reasoning-parser diagnostics. These are render-probe observations of the
selected template, not guarantees about generation. Providers remain separate
catalog entries even when their serving IDs match.

Older peers ignore the optional metadata addition. An older peer may advertise
a model without understanding `NATIVE_CHAT`; attempting native inference then
returns an explicit stream/support error. Native callers never switch to HTTP for peer transport
or silently select another provider.

## Private owner-control (`mesh-llm-control/2`)

Owned-node commands use a separate QUIC ALPN and do not consume a public mesh
stream type. Each bidirectional owner-control stream carries 4-byte
little-endian length-prefixed `OwnerControlEnvelope` messages: a handshake,
then typed request/response envelopes. Current unary client calls (`get_config`,
`apply_config`, and `refresh_inventory`) open one authenticated stream per
command and expect one response before closing. `watch_config` sends one
request, then receives either an initial `accepted` response
(`include_snapshot=false`) or `snapshot` response (`include_snapshot=true`),
followed by zero or more `update` responses until either side closes the stream.
The same 8 MiB inbound and outbound limit applies.

The client must receive an explicit owner-control endpoint token out of band.
Control endpoints are never derived from peer IDs, gossip, Nostr, route tables,
or `/api/status`. QUIC authenticates the explicitly pinned target endpoint;
the handshake contains signed ownership bound to the requester's live QUIC
endpoint identity. The server verifies same-owner authorization before decoding
and dispatching a command, then verifies the common requester and target node
IDs for every typed request.

The request and response oneofs are the owned-node command registry. Current
request tags are:

| Tag | Protobuf operation | Execution shape |
|---:|---|---|
| 2 | `get_config` | unary |
| 3 | `watch_config` | accepted stream |
| 4 | `apply_config` | unary |
| 5 | `refresh_inventory` | unary scan |
| 6 | `load_model` | unary (session intent) |
| 7 | `unload_model` | unary (session intent) |
| 8 | `ensure_model` | unary (session intent) |
| 9 | `drain_model` | unary (session intent) |

`scan-refresh` is the operator-facing CLI/API name for the existing wire
operation `refresh_inventory = 5`; tag 5 is not renamed or renumbered. The
server converts the oneof into an exhaustive typed `OwnedNodeCommand` and uses
one authenticated dispatcher for requester binding, target binding, request
ID, execution shape, deadline policy, and bounded response handling. There are
no opaque command names or JSON payloads on this ALPN.

### Inventory refresh response compatibility

`OwnerControlRefreshInventoryResponse.snapshot = 1` remains the legacy result.
Current servers add `inventory = 2`, containing:

```proto
message OwnerControlRefreshInventory {
  repeated OwnerControlInventoryEntry entries = 1;
  OwnerControlRefreshInventoryDisposition disposition = 2;
}

message OwnerControlInventoryEntry {
  string canonical_model_ref = 1;
  optional string display_name = 2;
  uint64 total_size_bytes = 3;
  CompactModelMetadata metadata = 4;
}
```

Entries are strictly sorted by `canonical_model_ref`. Metadata is optional and
retains the compact GGUF-derived fields needed by future private management
clients. `EXECUTED` means the caller led the scan; `COALESCED` means it joined
an in-flight scan. All successful joiners receive the same inventory snapshot.
The successful scan snapshot is also the sole source used to update the node's
available-model projection; there is no second disk scan.

Old clients ignore tag 2 and continue reading tag 1. New clients accept an old
server's snapshot-only response as a successful, compatibility-limited result
without inventing inventory or disposition data. Released peers are not
assumed to understand the new response field. A failed scan reports one
structured error to all waiters and preserves the last good runtime snapshot
and advertised availability.

Rich inventory entries are private command output. They are not persisted as a
raw response in `PeerInfo`, public gossip, runtime status, or `/api/status`, and
endpoint tokens are not advertised. Existing public model-availability fields
remain a separate projection of a successful local scan.

### Bounds and deadlines

- Client connect: 8 seconds; stream open: 2 seconds; handshake write: 2
  seconds; request write: 2 seconds.
- Client get/apply unary response: 5 seconds; client inventory response: 35
  seconds, covering the server's 30-second scan deadline plus margin; watch
  acceptance: 5 seconds. An accepted watch has no unary response deadline.
- Client lifecycle-command unary response: 5 seconds.
- Server handshake read: 2 seconds; request read: 5 seconds.
- At most 32 owner-control stream workers are active per connection. The
  permit is acquired before spawning request work.
- Request IDs never use zero, including after `u64` wraparound.
- A response that would exceed 8 MiB is replaced with the existing
  `CONTROL_UNAVAILABLE` error before transport write.

### Model lifecycle commands (tags 6-9)

`load_model` (tag 6), `unload_model` (tag 7), `ensure_model` (tag 8), and
`drain_model` (tag 9) are shipped additive owner-control commands on
`mesh-llm-control/2`. They create session-only desired intents on the target
node's reconciler and never mutate durable config.

- **`load_model`**: one-shot present intent. Accepts one canonical model
  reference. Returns accepted/current lifecycle state within the five-second
  lifecycle-command unary deadline.
- **`ensure_model`**: maintained present intent with bounded retry. Accepts one
  canonical model reference. Survives transient load failures for the session.
- **`unload_model`**: absent intent. Accepts one canonical model reference or
  instance ID.
- **`drain_model`**: draining-then-absent intent. Accepts one canonical model
  reference or instance ID. Already-admitted work finishes; new work is
  rejected. Unloads at zero in-flight or force-cancels at the configured drain
  deadline (default 30s, capped by `drain_timeout_max_secs`).

Responses return request/intent ID, accepted/current lifecycle state, resolved
model/instance when known, and bounded typed errors. They acknowledge queueing
within the lifecycle-command unary deadline and never wait for a model load to
complete.

Old peers that do not implement these commands return `UNKNOWN_COMMAND`, which
new clients translate to typed `CONTROL_UNSUPPORTED`. There is no silent
fallback to the public mesh.

### Adding future owned-node commands

Start/stop inference, configuration additions beyond the current typed
get/watch/apply operations, and long-running operation queries are design
targets only. Those future operations are **not shipped** by the owner-control
command surface described here beyond the model lifecycle commands above.

Every future command addition must include all of the following:

1. Additive typed protobuf request and response oneof variants with new tags;
   never repurpose an existing field or add an opaque command/payload registry.
2. A new exhaustive typed decoder/dispatcher arm and a small command executor
   under `mesh/owner_control/commands/`.
3. Shared requester identity, single target identity, non-zero request ID,
   same-owner authorization, execution shape, deadline, frame-limit, and
   structured-error policy.
4. Defined idempotency behavior. Long-running or mutating operations must also
   define progress, cancellation, disconnect, timeout, and process-restart
   semantics before implementation.
5. Explicit old-peer behavior, normally a structured unsupported-command
   result; never a silent public-mesh fallback or compatibility claim for an
   older binary.
6. Typed client support plus loopback-only REST and CLI facades, including any
   required compatibility alias.
7. A privacy review covering logs, public gossip, runtime status, endpoint
   tokens, command inputs, and command results.
8. Unit/compatibility tests and two-node evidence for success, wrong-owner and
   wrong-target rejection, bounds/deadlines, failure preservation, and public
   mixed-version join/routing coexistence.

## Protocol Generation

`NODE_PROTOCOL_GENERATION = 1`

Every protobuf message that carries a `gen` field must have `gen == 1`. Frames with any other value are rejected with a `BadGeneration` error. This applies to:

- `GossipFrame.gen`
- `RouteTableRequest.gen`
- `RouteTable.gen`
- `PeerDown.gen`
- `PeerLeaving.gen`

## Admission (Quarantine-Until-Gossip)

A newly connected peer is quarantined until it sends a valid `GossipFrame` with `gen = 1`. Until admission:

- Only stream 0x01 (GOSSIP) and 0x05 (ROUTE_REQUEST) are accepted.
- All other streams are rejected and the stream is closed.
- The QUIC connection itself stays open so gossip can complete.

A peer is admitted when its `GossipFrame` decodes successfully and passes validation checks.

A decoded `GossipFrame` can take many times its size in memory, so a node limits how much gossip from peers that aren't admitted it has decoded at once, over all connections and memberships: 2 MiB of frames up to 64 KiB, 8 MiB of larger frames that peers send on their own, and 8 MiB of larger answers to gossip this node asked for. 8 MiB is one frame of the largest size. Others wait for up to 10 seconds and are then refused. A node never waits for a peer while it holds a decoded frame. Admitted peers don't wait. With shared serving, each attached mesh has its own limit.

## Stream 0x01 — Gossip (`GossipFrame`)

Carries peer announcements. Both sides send a `GossipFrame` and read the other's frame.

```proto
message GossipFrame {
  uint32 gen = 1;                      // must equal NODE_PROTOCOL_GENERATION (1)
  repeated PeerAnnouncement peers = 2; // all known peers including self
  bytes sender_id = 3;                 // exactly 32 bytes; must match QUIC peer identity
  repeated SignedNodeRecord signed_records = 4; // records signed by the node they describe
  repeated SignedCacheAffinity signed_cache_affinity = 5; // signed cache-affinity evidence
  optional bytes peer_index = 6;       // which signed records the sender holds; see "Compact exchange"
}
```

Validation:
1. `gen == 1` — rejects legacy or future frames
2. `sender_id.len() == 32` — structural check
3. `sender_id == QUIC TLS peer identity` — anti-spoofing
4. Per peer: `endpoint_id.len() == 32`; HOST role requires `http_port` present
5. Per peer: the id inside `serialized_addr` must equal `endpoint_id`; a
   mismatched entry is dropped

`sender_id` authenticates only the hop. Unsigned `peers` entries about other
nodes are the sender's claims, not the described node's. Signed node records
close that gap.

### Peer model download refusal

`PeerAnnouncement.refuses_peer_model_downloads` (55) and
`NodeRecord.refuses_peer_model_downloads` (26) are set when a node runs with
`runtime.peer_model_downloads = false`. Such a node accepts a peer's
split-stage load only when the model files are already on its disk. A split
coordinator still queries its stage inventory, which never downloads, and
leaves it out of the split with `peer_model_downloads_refused` when the
inventory shows it would have to fetch. The split readiness API reports the
same reason from gossip alone.

Both fields are optional and additive:

- A node that does not refuse leaves them unset, so its bytes do not change.
- An older node ignores them. A field that is not there means the node
  accepts peer model downloads, which is the behavior before the field
  existed.
- A transitive relay cannot clear a refusal that the peer announced
  directly, because an older relay drops the field.

### Signed records

Node descriptions and cache-affinity records are signed by the node they
describe, with its endpoint key (the Ed25519 key behind `endpoint_id`). Relays
store each record and forward its bytes unchanged, so a record keeps fields a
relay's build does not know and cannot be altered on the way. Every kind uses the
same envelope under its own domain tag:

```text
signed    = endpoint_id[32] || seq[8, u64 BE] || issued_at_unix_ms[8, u64 BE]
            || body (protobuf bytes)
signature = Ed25519(endpoint key, domain_tag || signed)
```

| Kind | Frame field | Domain tag | Body | Max age | Future skew |
|------|-------------|------------|------|---------|-------------|
| Node record | `signed_records` (4) | `mesh-llm-node-record-v1\0` | `NodeRecord` | 1 hour | 10 minutes |
| Cache affinity | `signed_cache_affinity` (5) | `mesh-llm-cache-affinity-record-v1\0` | `CacheAffinityAdvertisement` | 2 minutes | 30 seconds |

The signature covers the transmitted bytes, so no canonical encoding is
needed: a receiver verifies the bytes, then decodes those bytes. The header is
fixed-width and the body is the only variable-length part, so the layout has
no length prefixes. A new layout gets a new domain tag, and a record of one
kind never verifies as another.

`NodeRecord` holds only what a node asserts about itself: role, version,
addresses, hardware, mesh and policy ids, served and requested models,
subprotocols, admission state, throughput, payment offers, peer model download
refusal, and the owner, genesis-policy and release attestations. It leaves out:

- hop measurements (`rtt_ms`, `latency_*`), which each relay sends unsigned in
  `SignedNodeRecord.hop`;
- fields derived from others (`primary_serving`, `served_model_identities`)
  and deprecated duplicates (the flat GPU fields, `available_*`);
- cache affinity, which changes every gossip round and travels as its own
  record kind so the node record is not re-signed for it;
- data that only goes to direct peers (`demand`, which current nodes send
  empty, `claimed_log_head`, `direct_admission_proof`), which stays on the
  sender's own unsigned entry.

`NodeRecord.peer_evidence` (protobuf field 27) carries up to eight opaque evidence references, each with a nonempty namespace of at most 64 bytes. Receivers accept values up to 2,048 bytes. Mesh hosts publish values up to 1,024 bytes during the rollout so older peers can still accept their signed records. The origin signature covers these references together with provider claims; local verifier plugins decide eligibility.

Receivers apply these rules to every kind:

1. A record must verify against the `endpoint_id` in its header under its
   kind's domain tag, and its body must decode and pass the same checks as
   the unsigned equivalent (shape checks for `NodeRecord`; bounds, freshness
   and routable-model filtering for cache affinity).
2. The highest `seq` per node and kind wins. A node's own record over its own
   connection may lower `seq` (for example after a restart with a slower
   clock); a relay can only move a record forward.
3. A record older than the kind's max age is dropped when it arrives through
   a relay, and no node forwards one. A node's own record over its own
   connection is still accepted when expired (for example after a restart
   with a slower clock). Every receiver drops records issued further in the
   future than the kind's skew, even from the node itself. Nodes re-sign a
   record whenever its body changes, but a node record in which only
   `throughput` changed at most once a minute. An unchanged node record is
   re-signed every 15 minutes, and cache affinity is re-signed every gossip
   round because its advertisement time changes.
4. In compatibility mode, an accepted node record replaces the frame's unsigned
   entry for the same node, and accepted cache affinity replaces the unsigned copy.
   The sender's own unsigned entry is always applied, because the connection
   authenticates it and it carries the direct-only data.

### Compact exchange

Two nodes that know `peer_index` exchange 64 bytes per peer instead of full
copies of peers that both already hold. The index is one flag byte followed by
entries in strictly ascending id order. Integers are big endian.

| Bytes | Field | Meaning |
|---|---|---|
| 32 | `id` | The peer's endpoint id |
| 8 | `seq` | Sequence of the signed node record the sender holds |
| 8 | `tag` | Bytes 32 to 39 of that record's signature |
| 8 | `cache_seq` | Sequence of its held cache-affinity record, or 0 if that has no entries |
| 4 | `rtt_ms` | The sender's own direct measurement, or `0xffffffff` |
| 4 | `rtt_age_ms` | Age of that measurement |

Flag bit 0 means **complete**: the sender relays no peer with a signed record
that isn't listed, except the receiver itself. Receivers ignore the other bits.
A malformed index (an empty field, another length, or ids out of order or
repeated) counts as no index and doesn't affect the rest of the frame.

A node that sends an index understands it. A node also puts the subprotocol
`compact-gossip`, major 1, in its own signed node record, so that a node that
holds the record can start with an index.

1. **First frame.** If the initiator holds a fresh record of the responder with
   that subprotocol: its own entry and records, a complete index, unsigned
   entries of peers without a signed record, and no other copies. The stream
   stays open. Otherwise: every copy and an empty, incomplete index. Where peers
   are screened, a responder that isn't admitted yet gets only the initiator's
   own entry and records, with an empty, incomplete index.
2. **Reply.** Without an index in the first frame: every copy and no index, as
   older nodes do. With one: the responder's own entry and records, its complete
   index, the copies the initiator lacks, and unsigned entries of peers without
   a signed record. A full first frame shows what the initiator holds through
   the records it carries.
3. The responder applies the first frame without waiting for a push: while the
   reply goes out, or before the reply if the mesh screens peers and has yet to
   admit the initiator.
4. **Push.** If the first frame had only the index and the reply's index is
   complete, the initiator sends the copies the responder lacks. The push has no
   entry about its sender, and a receiver ignores one. The responder waits for
   it for up to 10 seconds. A lost push doesn't fail the exchange.
5. If a reply to a first frame with only the index has no index, the initiator
   repeats the exchange with every copy.

An entry counts as a repeated record **only if** the receiver holds a fresh
record with the same `seq` and `tag`. It then processes its own held copy, with
the entry's latency. Any other entry does nothing by itself.

Entries count only from an admitted sender. The receiver applies them after the
rest of the frame, which may have admitted it, and drops them otherwise.

An entry of 64 bytes makes the receiver process a whole record, which no limit
on the frames of a peer covers. The records that an index names therefore count
like the same records in a frame, together with the cache-affinity records that
the frame brings for these peers: at most 4 MiB per frame, which is a random
selection if more are named. At once, a node processes at most 4 MiB from first
frames and pushes and 4 MiB from replies, for all peers together, or 256 MiB
decoded. The rest of the exchange never waits for this. A frame whose records
don't get their turn within 10 seconds mentions nobody by its index, nor does one
that comes while 64 others wait.

In one case, an entry changes how an unsigned copy counts. If the entry lists a
lower `seq` than the receiver's own record, and that record was issued less
than 180 seconds from now, the sender has yet to hear the news. The copy then
counts as a mention, and the content stays that of the newer record. After 180
seconds, the copy applies as usual, because a peer that restarted with an
earlier clock signs newer content with a lower `seq`. An older entry without a
copy does nothing, as an older signed record does.

Where only signed descriptions of third parties count, there are no such
copies, and an older entry does nothing. Its sender gets the newer record in the
same exchange, and mentions the peer once it lists that record.

The copies sent for a peer depend on the other side's index:

| Other side lists | Compatibility mode | Signed gossip required |
|---|---|---|
| The same `seq` and `tag` | None | None |
| No entry, or a lower `seq` | Signed and unsigned | Signed |
| A higher `seq`, or another `tag` | Unsigned | None |

The unsigned copy stays because a receiver may refuse a signed record that the
sender accepted, for example while one of the clocks is wrong. A cache-affinity
record alone is sent when the other side's is at least 30 seconds older and one
of the two has entries.

The limit on full replies per remote covers entries too. Past it, the responder
ignores the entries and replies with its own entry and an empty, complete index,
so that the initiator pushes every copy. The responder thus learns as much as
from a full first frame. If the initiator isn't admitted, the index in the reply
is empty and incomplete, and the initiator pushes nothing. A receiver ignores a
push if its sender is no longer admitted.

A node with more than 32,768 relayed peers sends full frames with an empty,
incomplete index. It gets no push then, so it learns of new peers from the
exchanges that it starts itself. A push carries at most 2,048 signed records,
and what doesn't fit follows in later exchanges.

### Signed-gossip enforcement and migration

The signed genesis policy's `require_signed_gossip` requirement selects the
mode for the whole mesh. The default is `false`, including policies created
before the field existed. Compatibility mode keeps unsigned `peers` copies,
including cache affinity, so nodes predating signed records can still relay
topology. It also keeps the old fallback: a relay can misdescribe another node
when no accepted signed record replaces its unsigned entry. Compatibility
mode must not be described as protecting against malicious relays.

With `require_signed_gossip = true`, receivers discard **every** unsigned
third-party entry, even if its signed twin is missing, invalid, expired, or
could not be verified within the work budget. Accepted relayed descriptions
and cache affinity come exclusively from origin-signed bytes. Senders omit the
redundant third-party `peers` copies. They retain exactly their own unsigned
entry for connection-authenticated state, admission proof, claimed log head,
and plugin keys. Hop measurements remain the relay's observations, not
assertions authenticated by the origin.

A host with a [peer evidence verifier](../../crates/mesh-llm-host-runtime/README.md#provider-evidence) receives gossip this way in either mode, but still sends third-party copies when the mesh does not require signed gossip. It relays neither copies nor signed records of a client, or of a provider whose evidence it has not accepted. It takes signed records about third parties only from a provider whose evidence it accepts, and drops the rest before verifying them.

The cutover is explicit mesh creation, after all intended participants support
this requirement. Set `[mesh_requirements] require_signed_gossip = true`,
create a new mesh with an owner-signed genesis policy, and distribute its new
signed bootstrap token. Joining nodes inherit the requirement. Changing the
flag changes the policy hash and mesh id; it is not a hot toggle on an existing
mesh. Reverting to compatibility mode also requires a new mesh and invitations.
No date or release silently changes existing meshes' policy.
An identity with a persisted strict genesis policy rejects conflicting creation
settings, including disabling signed gossip. Migration uses a fresh identity
namespace (a new `MESH_LLM_NODE_KEY_PATH`), preserving the old policy and identity
for the old mesh.

The canonical bytes of policies with the flag absent or false are unchanged.
A true flag appends the domain-separated bytes `\0require-signed-gossip-v1`
to the existing canonical policy encoding. A decoder that does not know the
field cannot validate that policy's original hash/signature, so it cannot
silently join under a weaker policy. Older participants must remain on a
compatibility mesh until upgraded.

Signature verification and body decoding run outside the membership lock.
Committing a verified record rechecks freshness and sequence against the
current held record, so a concurrent newer relay cannot be overwritten.
Each authenticated sender has a ten-second budget of 4,096 records and
16 MiB of signed bytes; at most two verification jobs run per node. The sender
accounting table is bounded at 2,048 active entries and does not evict active
quotas on churn. A provider a peer evidence verifier has already accepted is
admitted even to a full table, so free identities cannot stop its records from
being refreshed; a provider not yet accepted waits for a free entry.
Exhaustion defers signed records without clearing previously verified records
or enabling unsigned third-party fallback in strict mode.
An exchange waits up to 250 ms for a verification slot. Sender quota is charged
only after acquiring that slot; a timeout or cancellation while queued consumes
no quota. The blocking worker retains its concurrency permit even if its caller
is cancelled.

Gossip still obeys the 8 MiB control-frame limit and carries at most 4,096 signed
records per frame. Larger snapshots are sent in bounded portions, rotating
origins independently for each destination. The sender's own entries stay in
every frame; each relayed origin's unsigned compatibility entry, signed node
record and signed cache evidence travel together without rewriting signed bytes.
At most 2,048 destination cursors are retained; least-recently-used cursors may
restart after eviction. An individually oversized relayed origin is skipped
with a warning so other origins can progress. If the sender's own entries cannot
fit, heartbeats still treat the local error as deferred, neither a peer failure
nor proof of recovery. Malformed or oversized inbound frames remain protocol
errors. Frames already within both limits preserve their existing encoding.

Hosts and outbound clients apply the same per-frame limits to both gossip
requests and replies.

A small entry can decode into a large one, because an empty repeated message
takes 2 or 3 bytes on the wire. Before decoding, a receiver adds up what the
messages in each frame entry and in the body of each signed record would take.
None may take more than 32 times its size. This limit covers the messages, not
the spare room of the lists that hold them: up to four slots for one message, and
up to twice the messages in a long list.

The entries of one frame may also take at most 256 MiB together, and so may the
bodies of its signed node records. This total counts all lists with their spare
room, and all text. A record that turns out to be invalid gives its share back.
The receiver converts the entries to its own form, and that copy comes on top of
the total.

A receiver ignores a peer entry about another node that goes over a limit, and a
signed record whose body does. The rest of the frame still applies, so an honest
relay is not cut off for passing such an entry on. Any other entry over a limit
makes the whole frame invalid: ignoring it would hide a second entry of the
sender, or how many signed records arrived. Nodes list themselves after the peers
they relay, so relayed peers can use only three quarters of the total, and the
rest is kept for the sender's own entry and the signed records.

### PeerAnnouncement

Each `PeerAnnouncement` describes one node's state. Fields:

| Field | Description |
|-------|-------------|
| `endpoint_id` | 32-byte Ed25519 public key (node identity) |
| `role` | `WORKER`, `HOST`, or `CLIENT` |
| `http_port` | Required when role is HOST |
| `version` | Software version string |
| `gpu_name` | Comma-separated GPU model names when host enumeration is enabled |
| `hostname` | Hostname of the node |
| `is_soc` | `true` if running on a system-on-chip (e.g. Apple Silicon) |
| `gpu_vram` | Comma-separated per-GPU VRAM values in bytes |
| `gpu_reserved_bytes` | Comma-separated per-GPU reserved bytes when the platform reports a true reserved/unavailable metric |
| `gpu_mem_bandwidth_gbps` | Comma-separated per-GPU memory-bandwidth values in GB/s (gigabytes/sec) when known; the field name is retained for wire compatibility |
| `gpu_compute_tflops_fp32` | Comma-separated per-GPU FP32 compute-throughput hints when known |
| `gpu_compute_tflops_fp16` | Comma-separated per-GPU FP16 compute-throughput hints when known |
| `vram_bytes` | Advertised accelerator capacity in bytes: the placement budget peers size against |
| `hardware.memory` | Itemized view of `vram_bytes` (`MemoryInfo`, tag 4 of `HardwareInfo`, additive): `total_bytes`, `reserved_bytes`, `platform_reserve_bytes`, `configured_reserve_bytes`, `usable_bytes`, plus the informational `system_ram_bytes` and `ram_offload_bytes`; sent only when host enumeration is enabled |
| `hardware.memory.worker_device_pinned` | Optional flag (tag 8 of `MemoryInfo`). The worker already capped its budget for a local `--device` and ignores the coordinator's main GPU ordinal. The flag reveals no device ID. An absent flag keeps ordinal checks in place. A relay cannot override a direct pin. |
| `hardware.gpu_benchmark_unix_secs` | Optional measurement time in Unix seconds for the structured GPU bandwidths (tag 5 of `HardwareInfo`). Loading a cached result, sending a heartbeat or relaying a signed record preserves the original time. |
| `model_source` | Source identifier for the model (e.g. HuggingFace repo) |
| `primary_serving` | Primary model being served; backward-compat alias for `serving` |
| `serving_models` | Models currently being served |
| `available_models` | Models on disk, available to serve |
| `catalog_models` | This node's contribution to the mesh model catalog |
| `mesh_id` | Stable mesh identity (self entry only) |
| `requested_models` | Models this node has requested to load. Only its direct peers use them: a receiver ignores them on a third-party entry or a relayed `NodeRecord`. Relays leave them out of unsigned copies, but a relayed `NodeRecord` still carries the origin's list, which older receivers apply |
| `experts_summary` | legacy expert usage summary (`ExpertsSummary`; self entry only) |
| `rtt_ms` | Round-trip time to the reporting node in milliseconds |
| `demand` | Sent empty and ignored on receipt: a node's demand holds only requests it saw itself. Older nodes may still fill it on their self entry |
| `available_model_metadata` | GGUF-derived metadata for each available model |
| `available_model_sizes` | File sizes in bytes per model name |
| `serialized_addr` | JSON-serialized `EndpointAddr` for peer discovery |
| `admission` | Optional coarse inference admission state (tag 49, additive) |

These GPU telemetry fields are additive and optional. Older peers continue to interoperate by ignoring unknown `/1` protobuf fields, and the richer hardware reporting does not replace the existing model-metadata flow. For the shipped Skippy-enabled binary, GPU telemetry represents devices the embedded backend reports as runtime-selectable; platform probes are not a fallback source for advertised GPU count or usable capacity when Skippy reports no backend GPU. For clarity, `gpu_mem_bandwidth_gbps` values are serialized in GB/s (gigabytes/sec), matching benchmark output and CLI formatting; only the field name still carries the older `gbps` suffix for backward compatibility. ROCm `rocm-smi --showmeminfo` and Intel `xpu-smi` discovery expose used-memory counters rather than a true reserved/system-memory value, so `gpu_reserved_bytes` is intentionally omitted for those backends.

`hardware.memory` itemizes the capacity behind `vram_bytes`. `total_bytes` is the enumerated accelerator memory (the sum of device VRAM, or the unified working set on SoCs), `reserved_bytes` the driver/runtime reserve when the platform reports a true value, `platform_reserve_bytes` what the platform keeps back by policy on unified-memory hosts (the Tegra collector budgets 90% of physical RAM; zero for discrete GPUs, and zero on Metal while the survey reports the working set as the device memory), `configured_reserve_bytes` what the node owner withholds (the effective `defaults.hardware.safety_margin_gb`, plus whatever a `max_vram_gb` cap leaves out), and `usable_bytes` the remainder, so that `total_bytes = reserved_bytes + platform_reserve_bytes + configured_reserve_bytes + usable_bytes`. `system_ram_bytes` and `ram_offload_bytes` describe the node's local fit budget (its total system RAM, and the share of that budget backed by RAM, which is zero on an accelerator host unless its owner set `gpu.host_ram_offload`) and are never counted as accelerator capacity. `vram_bytes` remains the placement budget: the block explains it rather than replacing it, and peers that predate it ignore the field.

The split planner requires recent direct contact and a positive measurement
time less than 30 days old. A peer with a missing, future or expired timestamp
can still participate in a split using capacity and network costs. An older
reader ignores tag 5. A legacy bandwidth string alone carries no measurement
time, even if other hardware fields are present.

### Admission advertisement (tag 49)

The optional `admission` field (protobuf tag 49 on `PeerAnnouncement`) carries
a coarse inference admission enum so peers can route around nodes that are
temporarily not accepting work. The field is additive; old peers that do not
recognize it treat its absence as `UNSPECIFIED` and continue to use legacy
eligibility.

Enum values:

| Value | Meaning |
|-------|---------|
| `UNSPECIFIED` | Legacy/unknown; treated as eligible by old peers |
| `ACCEPTING` | Node is accepting new inference work |
| `ACCEPTING_DEPRIORITIZED` | Node is accepting but deprioritized |
| `REMOTE_PAUSED` | Remote/mesh inference is paused; local work continues |
| `ALL_PAUSED` | All inference admission is paused; management/owner-control remain reachable |

Advertisement modes (configured via `[runtime.activity].advertisement`):

- `none`: emit nothing. Old peers see no change.
- `availability_only`: publish hosted/serving availability as
  explicitly-known-and-empty while non-admitting. Does not emit the enum.
- `coarse_state` (default): emit the admission enum and also publish
  known-empty availability for old peers that do not recognize tag 49.
- `private_coarse_state`: emit the enum only when public-discovery mode is off; use
  known-empty availability publicly.

**Privacy**: the admission field encodes only the coarse state above. No raw
activity data, input events, app/window names, usernames, idle durations,
timestamps, or detector errors are ever encoded in gossip.

#### ExpertsSummary

```proto
message ExpertsSummary {
  uint32 total_experts = 1;
  uint32 expert_count_used = 2;
  repeated uint32 top_expert_ids = 3;
}
```

#### ModelDemandEntry

```proto
message ModelDemandEntry {
  string model_name = 1;
  uint64 last_active = 2;
  uint32 request_count = 3;
}
```

### GGUF Metadata in Gossip

Model metadata derived from GGUF headers is transported via `CompactModelMetadata` in the `available_model_metadata` field of each `PeerAnnouncement`. This lets peers learn model capabilities without downloading the file.

```proto
message CompactModelMetadata {
  string model_key = 1;
  string architecture = 10;          // e.g. "llama", "qwen2", "glm"
  string quantization_type = 18;     // e.g. "Q4_K_M", "IQ4_XS", "F16"
  string tokenizer_model_name = 11;
  repeated SpecialToken special_tokens = 12;
  float rope_scale = 13;
  float rope_freq_base = 14;
  bool is_moe = 15;
  uint32 expert_count = 16;
  uint32 used_expert_count = 17;
  // ... context_length, vocab_size, embedding_size, head_count, layer_count, etc.
}
```

Fields covered: architecture, quantization type, tokenizer, special tokens, RoPE parameters, expert counts, and standard transformer dimensions.

#### SpecialToken

```proto
message SpecialToken {
  string name = 1;
  int32 token_id = 2;
}
```

## Stream 0x03 — Tunnel Map (`TunnelMap`)

Sent after admission. Maps peer identities to local tunnel ports for B2B direct transfers.

```proto
message TunnelMap {
  bytes owner_peer_id = 1;       // exactly 32 bytes; must match QUIC sender identity
  repeated TunnelEntry entries = 2;
}

message TunnelEntry {
  bytes target_peer_id = 1;      // exactly 32 bytes
  optional bytes relay_peer_id = 2;
  uint32 tunnel_port = 3;        // must be in range [1, 65535]
}
```

`owner_peer_id` must match the QUIC connection identity. Frames with a mismatched owner are rejected.

## Stream 0x05 — Route Table (`RouteTableRequest` / `RouteTable`)

Used by passive clients and standby nodes to learn the current routing table without full gossip participation.

**Request:**
```proto
message RouteTableRequest {
  bytes requester_id = 1;  // 0 or exactly 32 bytes
  uint32 gen = 2;          // must equal NODE_PROTOCOL_GENERATION (1)
}
```

**Response:**
```proto
message RouteTable {
  repeated RouteEntry entries = 1;
  optional string mesh_id = 2;  // passive callers learn mesh identity here
  uint32 gen = 3;               // must equal NODE_PROTOCOL_GENERATION (1)
}

message RouteEntry {
  bytes endpoint_id = 1;  // exactly 32 bytes
  string model = 2;       // model being served (empty if not serving)
}
```

Serving a route table does not admit the requester. The requester is never added to `state.peers`.

## Stream 0x06 — Peer Down (`PeerDown`)

Broadcast when a node detects that another peer is unreachable. Requires reachability confirmation before the dead peer is removed from state.

```proto
message PeerDown {
  bytes peer_id = 1;  // exactly 32 bytes; the peer being reported as unreachable
  uint32 gen = 2;     // must equal NODE_PROTOCOL_GENERATION (1)
}
```

A node never broadcasts `PeerDown` for itself. The receiver confirms reachability (3s timeout) before acting on the report.

## Stream 0x07 — Peer Leaving (`PeerLeaving`)

Sent on clean shutdown (ctrl-c). Only removes the sender from peer state — not any other peer.

```proto
message PeerLeaving {
  bytes peer_id = 1;  // exactly 32 bytes; must match the QUIC sender identity
  uint32 gen = 2;     // must equal NODE_PROTOCOL_GENERATION (1)
}
```

`peer_id` must match the QUIC connection identity. Forged `PeerLeaving` frames (where `peer_id` names a different node) are rejected without any state change.

## Skippy Stage Artifact Transfer

Used by a Skippy worker to fetch missing Hugging Face layer-package artifacts from the coordinating node before falling back to normal local/HF package resolution. Mesh gossip only advertises support:

```proto
message MeshSubprotocol {
  string name = 1;              // "skippy-stage"
  uint32 major = 2;             // 2
  repeated string features = 3; // includes "artifact-transfer"
}

message MeshSubprotocolOpen {
  uint32 gen = 1;
  string name = 2;              // "skippy-stage"
  uint32 major = 3;             // 2
}
```

Outbound transfer uses mesh stream `0x0d` (`STREAM_SUBPROTOCOL`), followed by a length-prefixed `MeshSubprotocolOpen { name: "skippy-stage", major: 2 }`, the Skippy-owned stream kind `0x03`, a length-prefixed `StageArtifactTransferRequest`, a length-prefixed `StageArtifactTransferResponse`, and raw artifact bytes when accepted. Generation 8 requires this mesh-subprotocol path for control and artifacts; the dedicated stage ALPN accepts activation transport only.

**Request:**
```proto
message StageArtifactTransferRequest {
  uint32 gen = 1;
  bytes requester_id = 2;
  string topology_id = 3;
  string run_id = 4;
  string stage_id = 5;
  string package_ref = 6;
  string manifest_sha256 = 7;
  string relative_path = 8;
  uint64 offset = 9;
  optional uint64 expected_size = 10;
  optional string expected_sha256 = 11;
}
```

**Response:**
```proto
message StageArtifactTransferResponse {
  uint32 gen = 1;
  bool accepted = 2;
  uint64 total_size = 3;
  optional string sha256 = 4;
  optional string error = 5;
}
```

Privacy and safety properties:

- The capability is advertised as a boolean only; nodes do not gossip package inventories, file names, local paths, or cache contents.
- Requests are admitted-peer only and the `requester_id` must match the QUIC peer identity.
- Only `hf://namespace/repo@revision` package refs are served.
- Non-manifest artifact paths must be declared by the cached `model-package.json`, with matching manifest SHA, artifact size, and artifact SHA.
- Absolute paths, parent-directory traversal, and symlink escapes outside the managed Hugging Face repo cache are rejected.
- Transfers are streamed in bounded chunks; the protocol carries an offset, and
  the current client installs only freshly verified complete artifacts.
- Body reads use an idle timeout so a stalled peer cannot hang stage loading
  indefinitely.

## Out-of-Scope Streams

The following are explicitly NOT protobuf and are not described here:

- **0x02 / 0x04** — raw TCP relay for llama.cpp RPC and HTTP. No framing changes.
- **Nostr discovery payloads** — remain JSON (NIP-89 kind 31990).
- **Plugin streams (0x08 / 0x09)** — PLUGIN_CHANNEL and PLUGIN_BULK_TRANSFER; separate protocol, unchanged.
- **Invite/join token encoding** — unchanged.

## Compatibility

`mesh-llm/1` is the only supported control-plane protocol.

- Nodes advertise `mesh-llm/1` on accept.
- Scoped `mesh-llm/1` control-plane streams (0x01, 0x03, 0x05, 0x06, 0x07, 0x0b, 0x0c, 0x0d) use protobuf framing for their mesh-owned open/control frames.
- Skippy artifact transfer uses `STREAM_SUBPROTOCOL` (0x0d) to open `skippy-stage/2`, then Skippy-owned stream type `0x03`; only its request/response metadata is protobuf-framed, followed by raw artifact bytes when accepted.
