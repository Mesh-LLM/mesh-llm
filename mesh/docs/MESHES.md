# Mesh Workflows

To expose one locally loaded model to independent meshes without joining their
peer tables, see [shared full-model serving](SHARED_SERVING.md).

Mesh LLM nodes expose an OpenAI-compatible inference API on `9337` and a
management API plus optional web console on `3131`. A node can serve models,
join as an API-only client, or do both.

## Join tokens, discovery, and admission

A **private mesh** restricts membership through enforced
[admission control](#ownership-and-admission-control). Public discovery and
private membership are independent: advertising a mesh reveals its discovery
information, while admission policy determines who may participate.

Publishing discovery information to Nostr makes it public, with or without a
mesh name. Names help people find meshes; they do not restrict access. Private
membership requires enforced admission control. Private request routing is a
separate choice about which nodes may compute a request; see
[private routing](https://meshllm.cloud/docs/pages/private-routing/).

These are separate properties; a **join token** (also called an invite token)
does not by itself mean a mesh is private:

- **Token delivery:** `--join`, `--join-file`, `MESH_LLM_JOIN`, and
  `MESH_LLM_JOIN_FILE` supply the same kind of join input. The default
  `invite.token` file is another delivery mechanism. All can target an
  unpublished or published mesh; reading a file does not enable admission control.
- **Discoverability:** `--publish` advertises a mesh for discovery. A mesh you
  create without publishing is **unpublished**, not necessarily access-controlled.
  `--auto` discovers published meshes.
- **Admission:** describe the actual enforced policy, such as owner allowlisting
  or mesh version/build requirements. For a controlled private deployment,
  configure and verify that policy on the participating nodes rather than relying
  on the publication label or secrecy of an address.

The default join token encodes an endpoint identity and connection addresses.
It is connectivity material, **not a bearer authorization credential** proving
that its holder is allowed to join or run inference. Treat it as sensitive
connection information, but do not mistake withholding it for strong admission
control. Signed bootstrap tokens bind mesh genesis policy and bootstrap endpoints
and can expire; a signature does not by itself mean the joining owner is
allowlisted. Owner trust policy is separate (see [Ownership and admission
control](#ownership-and-admission-control)).

QUIC encryption protects traffic in transit; it does not decide which peers
are permitted to participate. This terminology clarification does not change
token formats, admission behavior, or the existing status enum values.

## Try the public mesh

```bash
mesh-llm serve --auto
```

`--auto` discovers published meshes, chooses the best candidate, joins it, and
starts serving if this machine has usable hardware. With no configured model, a
node with 1 GB to 8 GiB of local model-fit capacity (an 8 GB card counts,
unless `gpu.host_ram_offload` raises its fit budget past that) offers the
small-node default, including when it joins an existing mesh. The current default is the CPU-default
`meshllm/laya-multilingual-F16-GGUF`, which serves typed `/systemone` decisions
rather than chat completions. Larger nodes starting a new mesh keep the
chat-model tiers; an explicit `--model` or configured model takes precedence.
Use `mesh-llm client --auto` for an API-only node.

## Immutable mesh requirements

Mesh requirements are fixed when the mesh is created. For requirement-aware
meshes, changing mesh requirements creates a new mesh: changing the required
node version, protocol generation, release-attestation policy, or signed-gossip
requirement derives a new mesh id from the new policy hash. Trust policy is a
local owner-trust setting, not part of the immutable mesh requirements hash.

The release-attestation side of mesh requirements is build provenance only:
certified-build admission is not remote runtime attestation. A signed release
attestation proves a peer's binary was published by a trusted release signer.
It does not prove the remote process is actually running unmodified code, nor
that the host OS or hardware has not been tampered with. The shipped
`mesh-llm` executable uses embedded release attestation, and operators can
verify a stamped packaged binary with `cargo run -p mesh-llm-release-attestation -- inspect --binary <path-to-packaged-mesh-llm> --public-key-file <release-signing-public-key.json>`.
`valid` means a stamped package, `missing` is normal for unstamped local or dev
builds, and `invalid` means the bytes changed after packaging. Bare
`inspect --binary ...` is only sufficient for unstamped binaries that should
classify as `missing`; stamped packages require `--public-key-file` and
otherwise report `invalid` with an explicit error. Even `invalid` binaries still
follow the normal startup path unless mesh policy requires certified builds.

Requirement-aware meshes use signed bootstrap tokens. Unrestricted meshes can
use the default unsigned endpoint-token path; unpublished does not imply signed or owner-restricted.

Create an unrestricted mesh:

```bash
mesh-llm serve --model Qwen3-8B-Q4_K_M
```

Create a release-attestation-required public mesh:

```bash
mesh-llm serve --model Qwen3-8B-Q4_K_M --publish \
  --require-release-attestation \
  --release-signer-key ed25519:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef \
  --owner-key ~/.mesh-llm/owner-keystore.json \
  --owner-required \
  --trust-policy require-owned \
  --node-label lab-a
```

The release-attestation flags above are creation-time mesh requirements. The
owner-key and trust-policy flags are local owner-identity policy; they do not
change the mesh requirements hash.

Equivalent creation-time config:

```toml
[mesh_requirements]
require_release_attestation = true
release_signer_keys = ["ed25519:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"]
```

Join via signed bootstrap token:

```bash
mesh-llm serve --join <signed-bootstrap-token>
```

If a node does not satisfy the certified-build gate, the human-facing outcome is
"certified build required". The machine reason codes surfaced in logs, status,
and evidence are underscored: `certified_binary_required`,
`build_proof_invalid`, and `release_signer_untrusted`.

When migrating from an unrestricted mesh to a requirement-aware mesh,
recreate the mesh, republish it, and issue new signed bootstrap tokens.

### Require origin-signed relayed gossip

To prevent a relay from replacing another node's advertised models, payment
offers, or cache-affinity evidence with unsigned claims, create a mesh with:

```toml
[mesh_requirements]
require_signed_gossip = true
```

Put this in the creation node's config, or use `--require-signed-gossip`, and
start it with your owner key:

```bash
mesh-llm serve --model Qwen3-8B-Q4_K_M --require-signed-gossip \
  --owner-key ~/.mesh-llm/owner-keystore.json
```

Share the new signed bootstrap token with upgraded participants. Joiners inherit
the policy; they do not need to repeat the creation setting. The default remains
`false` for existing meshes and rolling upgrades. Old binaries that do not know
this requirement cannot validate a strict mesh's policy and must be upgraded
before joining. Switching either way requires a new mesh and invitations.

If the node already has a saved genesis policy, use a fresh node identity
namespace for the new mesh, for example a new `MESH_LLM_NODE_KEY_PATH`. Keep
the original identity and policy intact. Restarting a strict identity with
signed gossip disabled is rejected; it does not rewrite that mesh's policy or
migrate its peers.

Strict gossip authenticates who published a record. It does not prove that a
node is honest, certify its binary, or sign relay-measured latency and merged
model demand. Release certification remains a separate requirement. In paid
meshes this prevents unsigned offer substitution in routing; payment terms are
still independently checked by the payer before payment.

For an API-only participant in this strict mesh, use the same signed token:

```bash
mesh-llm client --join <signed-bootstrap-token>
```

<a id="start-a-private-mesh"></a>

## Create an unpublished mesh and join by token

```bash
mesh-llm serve --model Qwen3-8B-Q4_K_M
```

This creates an unpublished mesh, loads the requested model, opens the local API
and console, and prints a join token. Share it to let another node locate this
mesh; configure admission policy separately if membership must be restricted.

Traffic between Mesh nodes—including prompts, responses, and split-model activations—is
end-to-end encrypted by QUIC. If iroh falls back to a relay, the relay forwards
encrypted packets and cannot read the inference payload.

Join from another GPU node:

```bash
mesh-llm serve --join <token>
```

Join from an API-only client:

```bash
mesh-llm client --join <token>
```

### Join without putting the token in argv

The invite token can also come from a file or from the environment, which is
what a background service needs. These sources work for both unpublished and
published meshes and do not change their admission policy:

```bash
mesh-llm serve --join-file /home/you/.mesh-llm/invite.token
```

| Source | Flag / variable | Re-read after startup |
|---|---|---|
| argv | `--join <TOKEN>` | no |
| file | `--join-file <PATH>`, `MESH_LLM_JOIN_FILE` | yes — on every rejoin attempt |
| environment | `MESH_LLM_JOIN` | no |
| default file | `invite.token` beside the resolved config file | yes — on every rejoin attempt |

A file-backed token is re-read on every rejoin, so rotating an invite token is
just replacing the file's contents. That is true for the default file too: any
file-derived token is re-resolved on each rejoin attempt and is never frozen
into the running process, so a rotation retires the old token immediately.

When neither `--join-file` nor `MESH_LLM_JOIN_FILE` names a file, an
`invite.token` sitting beside the resolved config file is used automatically —
`~/.mesh-llm/invite.token` by default, or beside `MESH_LLM_CONFIG=<path>` in a
project-local setup, so rejoin state travels with the config. Exactly one fixed
filename is consulted, never a scan of the directory: owner keys, membership,
and genesis files live there too. An explicit `--join-file` or
`MESH_LLM_JOIN_FILE` always wins outright, and the default is only used when
that file exists — an operator who created it gets a startup error if it is
empty or unreadable, rather than a node that quietly serves standalone.

`mesh-llm setup --service` installs a unit that runs a bare `serve` and loads
`~/.config/mesh-llm/service.env` (`%APPDATA%\mesh-llm\service.env` on Windows,
read by the service host when the task starts, where
`MESH_LLM_SERVE_ARGS=--auto --model "C:\path with spaces\model.gguf"` adds
flags to `serve`, quotes keeping a path with spaces whole), so writing the token to
`~/.mesh-llm/invite.token` is enough to run a node joining that mesh as a service
with no unit edits and no env line at all, as long as the service started after
the token was written: a node that starts before `invite.token` exists runs
standalone and never looks for one later, so the first token needs a restart —
`schtasks /End /TN mesh-llm`, then `schtasks /Run /TN mesh-llm` on Windows,
`systemctl --user restart mesh-llm.service` on Linux, or
`launchctl kickstart -k gui/$(id -u)/com.mesh-llm.mesh-llm` on macOS. Once the
node has a token, the file is re-read on every rejoin, and a rotation is just
replacing its contents.
`MESH_LLM_JOIN_FILE=/path/to/invite.token` remains available when the token
lives somewhere else. `MESH_LLM_JOIN` that is set but blank is an error, not a
silent skip. Keeping the token out of argv and out of the unit file also keeps
it out of `ps`, `pgrep -a`, and `systemctl list-units` output.

### Multi-interface Linux and Docker hosts

On Linux hosts with several kernel-visible interfaces, especially
`docker run --network host` systems, iroh can discover and advertise Docker or
CNI bridge addresses such as `172.17.0.1`. If every host has the same bridge
address, peers may race the wrong local bridge instead of the real management
network.

Choose the host-to-host interface explicitly:

```bash
# seed
mesh-llm serve --split --bind-ip 10.1.2.3 --bind-port 47916 --model Qwen3-8B-Q4_K_M

# worker
mesh-llm serve --split --join <token> --model Qwen3-8B-Q4_K_M
```

`--bind-ip` binds mesh QUIC to that local address and filters the invite/gossip
direct-address set to the selected IP. Default Nostr mode can still keep
relay/public candidates; `--mesh-discovery-mode mdns` keeps startup LAN-only.
Use `--listen-all` only for the local HTTP API/console listener; it does not
select the mesh QUIC interface.

### macOS Local Network privacy preflight

Before interpreting a same-LAN join failure on macOS, complete the Local Network
privacy gate in the repository's `deploy-macos` skill on **every** participating
Mac. Run the exact signed app/binary identity from the same app, service, or
interactive context that the test will use, and clear any Local Network alert on
the logged-in desktop. A raw UDP test or an invite that contains the expected
LAN candidate is not sufficient: the deployed process can still be blocked.

For a split run, collect a path observation from both nodes before collecting
performance data. The expected steady state is `path_type=direct`, an
`observed_direct_remote_addr` on the intended LAN, and
`observed_via_relay=false`. If the path stays relayed or unknown, classify the
run as a networking preflight failure until Local Network authorization and the
responsible code identity have been checked; do not attribute it to Iroh path
selection first.

## Publish your own mesh

```bash
mesh-llm serve --model Qwen3-8B-Q4_K_M --publish
```

`--publish` advertises the mesh for Nostr discovery so other users can find it
with `--auto`, `--discover`, or `mesh-llm discover`. Published meshes are
republished periodically and include a TTL; if the node exits, the publication
ages out.

Public discovery is separate from admission. A public mesh can still reject
nodes that do not satisfy its creation-time requirements.

Add a friendly discovery name:

```bash
mesh-llm serve --model Qwen3-8B-Q4_K_M --publish --mesh-name "lab-a"
```

Join a named mesh:

```bash
mesh-llm serve --discover=lab-a
mesh-llm client --discover=lab-a
```

Without `--publish`, `--mesh-name` is only a local/friendly label. The name does
not publish the mesh. Sharing its join token lets recipients locate it without public discovery; neither action defines admission policy.

## Blackboard privacy

Blackboard is an external plugin. Once installed and configured, it shares
status, questions, and notes with peers in the current mesh.

```bash
mesh-llm plugins install blackboard
```

On a public mesh, blackboard posts are visible to all peers in that mesh. Do not
post secrets, credentials, private model paths, customer data, or anything that
should not leave your trust boundary. Use an unpublished mesh with enforced
owner/trust admission when blackboard messages need to stay inside a controlled group.

## Browse discovery

```bash
mesh-llm discover
mesh-llm discover --name "lab-a"
mesh-llm discover --model qwen --min-vram 24
mesh-llm discover --auto
```

`discover --auto` prints the best invite token, which is useful for scripts.
It skips publishers at their client limit, trying the next ranked mesh if needed,
and exits nonzero if all matching publishers are full. Browsing still lists them.
When some Nostr relays stay silent, `discover` prints an `N of M Nostr
relay(s) answered` line. It exits nonzero when no relay answers, or when
nothing matched and no relay reached EOSE below the requested event limit,
so scripts can tell an unreachable or incomplete search from an empty one.
Listings received before interruption or truncation remain usable, but cannot
prove an unlisted mesh is absent. `serve --auto` refuses to start a new mesh
unless a relay completed a query below the requested event limit. When no relay
answers at all, it waits and asks again every 15 seconds, so a node started
before its network is up joins once it is. Until then it serves nothing, not
even its own model: start without `--auto` and `--discover` to use that model
offline. The node then gets a
[new identity](#discovery-mode-identity-transitions), unless `--publish` keeps
it public. Partial results can still supply join candidates. `client --auto`
reports discovery outages but starts its local API and continues discovery
instead of exiting.
When using `--mesh-discovery-mode mdns`, discovery is LAN-scoped: mDNS TXT
records advertise bounded capacity/model summaries and a token fingerprint.
When the management API is reachable from LAN peers, for example with
`--listen-all`, they also advertise a short-lived proof challenge and
`/api/discovery/lan-details`. They never carry the raw invite token. A node can
request local detail from that endpoint only by posting proof derived from the
matching invite token, and mDNS re-discovery uses the same supplied-token gate
if peers are lost.

## Console and management API

The console is available at:

```text
http://localhost:3131
```

The management API stays available even when the UI is hidden with
`--headless`:

```bash
mesh-llm serve --auto --headless
curl -s http://localhost:3131/api/status | jq .
curl -s http://localhost:3131/api/discover | jq .
```

Infrastructure liveness probes can use `GET /health`. It returns HTTP 200 with
JSON as soon as the management process can answer, including when the node has
not joined a mesh or has no model ready. The response also includes a compact
`mode`, `mesh`, and `serving` summary; those nested fields are readiness
signals, not liveness gates. Use `/api/status` for the full mesh and runtime
payload. `mesh.status` is `standalone` when there are no admitted peers,
`connected` when an admitted peer has a current control connection, and
`disconnected` when membership exists without a current connection.
`serving.status` is `healthy`, `starting`, `idle`, or
`not_applicable` (client mode), with `degraded` or `unhealthy` reporting local
terminal failures. The response's `mode` is exactly `worker`, `client`, or
`serving`.

`/api/status` reports whether the local mesh publication is `private`,
`public`, or `publish_failed`. `/api/discover` follows the active discovery
mode: Nostr mode returns public relay results, while mDNS mode returns LAN
advertisements with token fingerprints and challenge metadata only.

The same status payload also includes `routing_affinity.target_reputation`.
Those counters are local behavioral health signals used by the current proxy to
avoid peers that recently timed out or returned unavailable. They are not
gossiped, not persisted as mesh trust, and not proof of a peer's identity or
model honesty. See [NODE_REP.md](NODE_REP.md) for the local reputation model,
status fields, and testing boundary.

<a id="private-ownership-and-trust"></a>

## Ownership and admission control

For controlled membership, initialize an owner key and configure owner
allowlisting on the participating nodes. The default trust policy is `off`;
`require-owned` requires valid ownership but is not an owner allowlist.
`allowlist` additionally checks the owner against the local trusted-owner set.
Owners added with `auth trust add` are only enforced under `allowlist`, and
revocations under `require-owned` or `allowlist`:

```bash
mesh-llm auth init

mesh-llm serve --model Qwen3-14B \
  --owner-key ~/.mesh-llm/owner-keystore.json \
  --node-label studio \
  --trust-policy allowlist \
  --trust-owner <owner-id>
```

To keep the policy in the trust store instead, so a bare `mesh-llm serve` (for
example a service installed with `mesh-llm setup --service`) enforces it, set it
once. `--trust-policy` still overrides the stored policy, and running nodes pick
up the change at their next start:

```bash
mesh-llm auth trust add <owner-id>
mesh-llm auth trust policy allowlist
```

Trusted owners and revocations do not need a restart: a running node reads its
trust store again on every heartbeat, about once a minute, and then drops and
disconnects each peer its policy no longer accepts. Owners passed with
`--trust-owner` stay trusted unless they are revoked.

If the file is missing or does not load, a running node keeps the trust it last
loaded. The next start is different: without the file the node has an empty
trust store, with no revocations, and no policy (`off`) unless `--trust-policy`
sets one. With a file that does not load, the node does not start.

Related commands:

```bash
mesh-llm auth status
mesh-llm auth sign-node --node-label studio
mesh-llm auth trust add <owner-id>
mesh-llm auth trust list
mesh-llm auth trust remove <owner-id>
mesh-llm auth trust policy <off|prefer-owned|require-owned|allowlist>
```

## Serve one model into several meshes

An embedded node can be a member of further meshes while it serves, without
loading its models again: the Rust SDK's `MeshNode::add_membership`, described
in the [SDK README](../crates/mesh-llm-sdk/README.md#serve-into-further-meshes).
Each membership is a separate node identity with its own owner allowlist
(always enforced), peers, gossip and loopback API port, sharing the serving
node's models and hardware. It never peers with the serving node or its other
memberships, and refuses peers that announce a different mesh, so its peers do
not see the serving node's own mesh or its other memberships. Requests from them
run on the local model only. Memberships do not carry split-stage transport,
plugins or owner control.

SDK memberships currently use unsigned invitations and do not support mesh
requirements. Enabling `require_signed_gossip` for the primary node protects
that node's mesh; it does not enable the policy for its additional memberships.
Their verification work budgets and peer records remain independent.

## Networking notes

- Discovery uses Nostr relays by default.
- `--mesh-discovery-mode mdns` is LAN-only discovery and transport startup:
  it does not contact Nostr relays, does not register with public iroh relays,
  and does not run raw public STUN probing. mDNS TXT records contain only a
  token fingerprint plus, when the management API is LAN-reachable, challenge
  metadata; joins and LAN detail requests still require proof from a matching
  supplied invite token.
- Mesh connectivity uses managed iroh relay infrastructure by default when
  direct paths are unavailable in Nostr mode.
- Self-hosted relays are set with `network.iroh_relays` and
  `network.nostr_relays` in `config.toml`, or for one run with the hidden
  `--relay` and `--nostr-relay` flags. A config named with `--config` or
  `MESH_LLM_CONFIG` that does not exist stops the node instead of starting
  it on the managed relays. They are meant for lab and private deployments;
  normal users should not need to run their own relay.
- `/v1` request routing and Skippy stage traffic are separate paths. HTTP
  routing is latency-tolerant; stage splits require selected peers with suitable
  topology and latency.

## Admission advertisement

Nodes advertise a coarse inference admission state to mesh peers through an
additive optional field in peer announcements. This lets peers route around
nodes that are temporarily not accepting work without breaking mixed-version
meshes.

The admission enum values are: `UNSPECIFIED` (legacy/eligible),
`ACCEPTING`, `ACCEPTING_DEPRIORITIZED`, `REMOTE_PAUSED`, and `ALL_PAUSED`.
Old peers that do not recognize the field treat its absence as eligible and
continue normal routing.

Advertisement behavior is configured via `[runtime.activity].advertisement`:

- `none`: emit nothing.
- `availability_only`: publish hosted/serving availability as
  explicitly-known-and-empty while non-admitting.
- `coarse_state` (default): emit the admission enum and also publish
  known-empty availability for old peers.
- `private_coarse_state`: emit the enum only when public-discovery mode is off; use
  known-empty availability publicly.

**Privacy**: only the coarse admission state is advertised. No raw activity
data, input events, app/window names, usernames, idle durations, timestamps, or
detector errors are ever encoded in gossip.

### Discovery-mode identity transitions

Switching between unpublished operation and Nostr public discovery (`--auto`,
`--publish`, or `--discover`) starts a fresh node and mesh identity in either
direction. The active node key, Nostr key, mesh ID, last-mesh hint, signed
genesis policy, and adopted membership are cleared. Other node-key namespaces,
owner-account credentials, and trust-store settings are preserved. Restarts
within the same discovery mode retain identity; a node's expired invite cannot restore
the membership it had before it crossed this boundary. A supplied fresh invite can
still join its intended mesh normally. If a start is stopped while it deletes these
files, the next start finishes that first, in whichever mode it runs. If a start can't
delete them and none is gone yet, it refuses to run, and the previous mode still starts
with the old identity. A node that waits for its network applies this again before each
try, because another start can change the mode meanwhile.

This applies to nodes that run on their saved key. A node on a throwaway key
(`MESH_LLM_EPHEMERAL_KEY`, or `mesh-llm client` without `MESH_LLM_NODE_KEY_PATH`)
never changes or deletes the files listed above, so starting one next to a `serve`
node does not rotate that node's identity. Its own ownership certificate
stays in memory. Other state is still shared with that node, such as `peer_blocks.json`
and `receipt-evidence/`.

- Such a client keeps its last-mesh hint and adopted membership in files of its own
  (`~/.mesh-llm/client-*`), and forgets them when it crosses the same boundary. While
  it has no membership file, an expired invite you supply is also accepted if it
  matches the saved identity's membership, which is where clients kept theirs before.
- A run with `MESH_LLM_EPHEMERAL_KEY` keeps neither. After its invite expires it can
  rejoin the mesh it is running in, but once restarted it needs a fresh invite.
