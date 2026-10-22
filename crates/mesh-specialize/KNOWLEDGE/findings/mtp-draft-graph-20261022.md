# Native MTP recursive draft graph: blocked by execution ownership

Date: 2026-10-22. Lane: m6-draft-graph.
Source revision: a1bcf383b72cc50e0470f8ef7dedac945b0df2ed.
Status: blocker report under the assignment's explicit alternative stop condition.
FLAG: none. MESH_SPECIALIZE_MTP_DRAFT_GRAPH is not implemented or parsed.
Class: EXACT is the requirement for a future graph; this change is documentation
only and changes no arithmetic or runtime behavior. Default: existing eager draft.
Carrack qualification pending.

## Finding

The existing recursive forward cannot be enclosed in a CUDA capture. It has no
allocation-free, prebound, explicit-stream entry point. Implementing one requires
extracting shared resident operator launches and adding a session/module binding
point, beyond minimal hooks in resident_native_mtp_forward and suffix.rs. This is
a module-structure blocker, not a claim that CUDA cannot execute this graph.

Paths below are relative to crates/mesh-specialize/src/kernels/cuda/.

| Evidence | Consequence |
| --- | --- |
| stream_forward/speculation/decode/suffix.rs:45-70 | start and recurse invoke eager forwards and retain only returned hidden buffers in a round-local Vec. No graph or intermediate owner survives the round. |
| resident_native_mtp_forward/device_tokens/routing.rs:141-160 | forward_chained installs token routes and calls the ordinary forward with a placeholder host token. Routing does not change operator allocation or stream ownership. |
| resident_native_mtp_forward/execution/rows.rs:25-36 | The host cursor transaction supplies past and commits after eager execution. A capture cannot itself advance this host transaction on later replays. |
| resident_embedding.rs:150-154,190-197 | Even a device token input allocates residual, normalized and diagnostic output buffers, then resolves and launches the kernel. |
| native_mtp_q8_fc_operator/launch.rs:238-290 | Device-input FC allocates its output and uses the default-stream launcher. |
| native_mtp_q8_projection/launch.rs:319-391 | QKV, output and MLP projections allocate output, resolve the function and launch on the default stream. |
| native_mtp_q4_operator/resident/launch.rs:237-279 | The proposal head allocates raw and BF16 outputs per call and launches on the default stream. |
| resident_attention_prepare.rs:114-153 | RoPE offsets are host-computed; preparation allocates four buffers and resolves its by-value kernel. |
| resident_native_mtp_forward/attention_ops.rs:81-101 | past selects a host-side RoPE table byte offset; capture would freeze it. |
| resident_attention_core.rs:80-128,149-190 | Attention prepares per-call workspace and outputs, and launches with by-value past. |
| resident_attention_split.rs:65-93,102-156 | Split attention allocates its workspace and embeds plan dimensions, including past, in legacy-stream launches. |
| resident_greedy.rs:103-117,160-201 | Greedy scratch is already persistent, but enqueue still resolves and launches kernels through the legacy-stream path. |
| driver.rs:432-436,673,750-757 | Buffer allocation is rejected during capture before checking the pool; function resolution and default-stream launch are also guarded. |
| driver_graph.rs:134-158 | Capture guards explicitly reject these host operations. Entering a nonblocking stream does not reroute Function::launch. |
| driver_pool.rs:8-10,162-168 | Pool reuse is ordered only on the legacy stream. synchronize_unless_pooled already skips success-path synchronization when the default-on pool is enabled. Removing those calls alone does not solve capture. |
| resident_mtp.rs:41-61; stream_forward/speculation/decode.rs:280-298 | Session creation owns state/cursor only and receives no module. The caller constructs session and token chain separately. |
| resident_native_mtp_forward.rs:144-148; stream_forward/speculation.rs:66-71 | Model construction receives weights/config, not the module or session. It cannot bind a startup graph to session state. |

The strongest deterministic blocker is driver.rs:432: the first embedding output
allocation fails during capture even on a fully warmed pool. Bypassing that guard
would still encounter function-resolution and default-stream guards. Removing the
guards would violate the documented nonblocking-stream lifetime contract.

## Alternatives rejected

- Warm the pool and capture the current forward: allocation requests remain
  forbidden, dropped temporaries return to a pool that can reuse captured addresses,
  and launches remain on the wrong stream.
- Capture once for a concrete host past: RoPE addresses and attention dimensions
  become stale on the next round. Recapturing every round misses the requested replay.
- Put a second complete launch stack in a new draft module: possible in principle,
  but duplicates embedding, normalization, Q8/Q4 binding validation, attention and
  greedy launch contracts rather than reusing them. The shared operators have no
  run-into/explicit-stream interfaces. This is a substantial parallel execution
  implementation, not the requested minimal hooks.
- Allocate lazily in NativeSuffix: violates session-creation allocation and startup
  failure requirements. Its lifetime ends before teacher work and the next round.
- Add a flag that always rejects or falls back: does not deliver graph execution.

## Required restructure

1. Split shared resident operators into a checked preparation phase and an enqueue
   phase accepting ActiveStream, pre-resolved Function handles and caller-owned
   output/scratch spans. Cover embedding, norms/add, Q8 FC/projections, Q4 head,
   attention prepare/core/split and greedy selection. Keep eager wrappers and their
   arithmetic as the independent control. Keep the driver's capture guards intact.
2. Add a native draft session/program constructor with module, native model, state,
   capacity and token-chain ownership available together. This requires coordinated
   edits to resident_mtp.rs or a native-specific session wrapper and the construction
   site in speculation/decode.rs. Tie the graph's lifetime to both module and weights;
   destroy executables and drain work before any captured owner is replaced.
3. Allocate a rows=1 arena at that constructor: gathered embedding, norm residual/
   BF16/FP32 planes, hidden norm, 10240-wide concatenation, FC, 14336-wide QKV,
   gathered query/gate/K/V, prepared Q/K and diagnostics, capacity-sized split
   workspace, gated attention, attention projection/residual/norm, 34816-wide
   gate/up, 17408-wide activation, down/residual/final hidden, 131072-row Q4 raw
   and BF16 logits, greedy partials, token records and device positions. Retain
   diagnostic outputs required by the existing ABIs until they explicitly admit
   null pointers. Use distinct persistent hidden input/output buffers or a checked
   in-place schedule; never return a graph-owned allocation to the legacy pool.
4. Reuse existing attention_qk_prepare_position, attention_kv_append_position,
   causal_attention_bf16_position and attention_split_decode_bf16_position entries.
   Keep the current M=1 attention profile and split plan arithmetic. Resolve all
   handles before capture. Reject unsupported profiles/formats and host selection
   during construction with the requested flag name in the error.
5. Prefer fixed-slot captures for each recursive suffix transition, or one combined
   capture per proposal count. Each step binds a fixed predecessor token slot and
   a fixed output slot. Upload per-step past words once at the round boundary and
   use each step's device pointer. This avoids a new device cursor/slot kernel.
   Retain the eager host-seed step. For count=4 the existing suffix loop performs
   start once and recurse twice: count-2 replayed steps, not four extra forwards.
   count=1 has no draft forward; count=2 has no recursive graph replay.
6. Make the legacy-seed-to-graph and graph-to-readback boundaries explicit. A
   nonblocking stream does not inherit ordering from the legacy stream. Complete
   seed work before the graph reads hidden/slot 0, then enqueue the persistent
   hidden copy and replays on the graph stream. Synchronize that stream once
   before the existing validated chain read. Per-round boundary synchronization
   is allowed; per-op synchronization and allocation are not. Preserve ProducedPrefix
   routing validation and mark slots produced only for successfully submitted work.
   Rewind the host draft cursor to the base exactly as today; leave teacher eager.
7. Parse MESH_SPECIALIZE_MTP_DRAFT_GRAPH=off|on once, default off. Off must enter
   the untouched eager route. On must validate token mode, device selection,
   attention profile, module entries, capacity and all captures during session
   initialization, before accepting decode work. No eager fallback. Keep graphs
   bound to the state allocation and invalidate them on replacement, including
   session reuse. Use a bounded, explicit rejection for unsupported teacher-seed
   mode until that route is implemented and tested.

The shared operator owners in item 1 and session-construction caller in item 2
are outside this lane's write scope. Coordinate these interfaces with the parent
before restarting implementation; do not touch draft_prefill.rs or FP8 attention.

## Operator check design

Proposed, not installed:

    xtask specialize mtp-draft-graph-check --ptx PATH --device N --artifact PATH --rounds N --output NEW_FILE

Use actual native MTP weights and two independently allocated sessions cloned from
one initialized KV prefix. For every case, restore identical KV, seed and hidden
inputs, execute the current eager suffix on one and the captured suffix on the
other, and compare every proposal token and every BF16 hidden output word after
each recursive step. Include counts 1..4, multiple past positions through the
capacity boundary, repeated reuse of each capture, changed seeds/hidden inputs,
rejection/rewind followed by teacher work, malformed selection flags, and explicit
unsupported-mode startup failures. Change positions without recapture to detect
frozen RoPE/cache addresses. Check no stale token slots enter shorter rounds.

Write all_passed, first mismatch coordinates, per-step token/hidden comparison
counts, capture/replay counts, allocation counts and eager_seconds/graph_seconds.
Timing is informational only; synchronize equal work boundaries and exclude initial
capture from replay timing. A mismatch exits nonzero. This compares against the
existing eager arithmetic, not another call through the new graph enqueue path.
No model throughput claim follows from this operation check.

## Local validation and limits

Read-only source tracing and clean-branch inspection on Darwin arm64. No GPU was
available. No code, kernel, xtask route, flag parser or runtime behavior was changed.
Contract verification steps 1..4 were not run under the explicit blocker alternative;
steps 5 and 6 are inapplicable because xtask and kernels were not touched. No exit-0
claim is made for those commands. Documentation whitespace and commit validation
are recorded in the lane handoff. No GPU identity or timing result was collected.
Carrack qualification pending.
