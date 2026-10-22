# Native MTP recursive draft graph

## Implementation follow-up: lane m6c, 2026-10-22

The authorized checked bindings and recursive route extraction remove the two
earlier blockers below. The implementation uses

    MESH_SPECIALIZE_MTP_DRAFT_GRAPH=off|on

Unset means off. Class: EXACT, pending GPU evidence. Off keeps the eager suffix
arithmetic and routing. On requires HostSeedDeviceSuffix, device proposal
selection, and the split-decode BF16 draft attention profile. Unsupported modes
fail before target prefill; missing graph functions fail during request setup.

The new cuda/native_draft_graph launch stack prebinds existing PTX Functions and
allocates rows-one intermediates, diagnostics, split workspace, greedy partials,
input/output hidden rows, token records and device position storage once per
request. It captures the recursive forward on first use. A count-four suffix
performs its existing eager host-seed start followed by exactly two replays.
The same executable uses fixed internal token/hidden addresses; ordered DtoD
copies connect the checked chain slots and update its past word before each
replay. This avoids new device kernels and inline assembly sites. No assembly
inventory change or NVPTX rebuild is required.

The round boundary completes legacy seed work, uploads both recursive positions,
and copies seed hidden on the nonblocking graph stream. All recursion enqueues
there, with one graph-stream completion before the existing validated read_chain.
Cursor transactions and ChainRoutes complete only after successful enqueue;
errors retain poisoning and context drain. The graph drops before its persistent
buffers and before request state. MTP_SESSION_REUSE keeps session allocations but
creates a fresh graph owner for each request, so reset invalidates old captures.

The operator check is:

    xtask specialize mtp-draft-graph-check --artifact PATH --ptx PATH --device N --output NEW_FILE

It loads real native weights, runs a four-token target/draft prefill, forks two
independent draft sessions, and compares eight count-four suffix rounds. Every
proposal token and every start/recursive hidden byte is compared against the
existing eager forward, including sixteen replays across changing past positions
and seeds. Each round rewinds and teaches both sessions identically. A failed
comparison or execution writes all_passed=false and exits nonzero. Per-step
timing is informational; the capture-containing sample is explicitly marked.
No kernel time is presented as model throughput.

Local verification: mesh-specialize and xtask format checks passed, native
Clippy passed for both crates, and all 912 mesh-specialize library tests passed.
Linux mesh-specialize Clippy reports only the pre-existing errors listed in
the run's base-clippy-linux.txt, with zero changed-file diagnostics. Linux xtask
Clippy is blocked by missing x86_64-linux-gnu-gcc in aws-lc-sys as well as those
base errors. No local CUDA GPU is available, so equality, sanitizer
coverage, end-to-end token identity and performance remain unmeasured.
Carrack qualification pending.

The reports below are retained historical blocker analyses, not current status.

Date: 2026-10-22. Lane: m6-draft-graph.
Source revision: a1bcf383b72cc50e0470f8ef7dedac945b0df2ed.
Status: blocker report under the assignment's explicit alternative stop condition.
FLAG: none. MESH_SPECIALIZE_MTP_DRAFT_GRAPH is not implemented or parsed.
Class: EXACT is the requirement for a future graph; this change is documentation
only and changes no arithmetic or runtime behavior. Default: existing eager draft.
Carrack qualification pending.

## Follow-up lane m6b: checked bindings remain private

Reviewed revision: `1ada72c572e959fc22f6a058aa768f01785e12aa`.
The m6b assignment explicitly permits a separate persistent launch stack under
`cuda/native_draft_graph/`. That resolves the earlier objection to duplicating
launch bindings. No shared Q8, Q4, embedding, or attention operator extraction is
required by that approach. The remaining blocker is access to the existing draft
model and validated token-chain transaction, outside the m6b write scope.

All paths in this section are relative to `src/kernels/cuda/`.

- `resident_native_mtp_forward.rs:76-96` keeps `target_owner`, `native`, RoPE
  tables, selector, proposal map, and chain route private. `Draft::Native` exposes
  only a reference to this model at `resident_speculation/draft_adapter.rs:9-11`.
  Its public methods do not expose the native resident weights needed to prebind
  Q8/Q4 pointers. `stream_forward/speculation/decode.rs` receives that model reference rather
  than the original native owner. A new sibling module cannot access these fields.
- `resident_native_mtp_forward/device_tokens.rs:113-131` keeps the chain buffer
  and `ProducedPrefix` private, with `slot()` visible only within
  `resident_native_mtp_forward`. Neither suffix.rs nor a new sibling graph module
  can obtain the existing chain's input/output device addresses through this API.
- `resident_native_mtp_forward/device_tokens/routing.rs:138-154` is the only
  exposed recursive operation. It obtains `progress.recursive(...)`, installs
  `ChainRoutes`, executes the eager `self.forward(...)`, and calls `complete()`.
  `ChainRoutes::set` is private at line 22. Exposed seed/suffix-start routes cannot
  substitute for recursion because they require an empty produced prefix.
- `resident_native_mtp_forward/device_tokens/progress.rs:77-98` updates the
  produced count only through `complete(plan)` and requires exact equality in
  `validate_read(count)`. `routing.rs:160-173` calls that validation before the
  existing readback and decode. After the eager start, the produced count is one.
  Even perfect graph writes to slots 1 and 2 would therefore fail count=4's
  three-slot read with `device token read count 3 differs from produced prefix 1`.
  This is a source-derived consequence, not a GPU execution result.

### Minimal shared-module change needed

Add a checked binding API to `resident_native_mtp_forward::Model`, visible within
`crate::kernels::cuda`, that borrows the target and native resident weight owners
and validates device selection. RoPE tables and the proposal map can either be
borrowed through that API or independently allocated by the graph owner from the
same checked config and native views. Do not expose arbitrary mutable fields.

In `resident_native_mtp_forward/device_tokens/routing.rs`, extract the preparation
portion of `forward_chained` into a `route_chain_recursive(context, chain)` method
returning the existing `ChainRoutes` guard. Add a checked accessor on that guard
for its predecessor ID and output record/ID/flag addresses, using `chain.slot`
and its saved `SlotPlan`. The graph caller must retain the guard during enqueue,
call `complete()` only after successful submission, and preserve its existing
failure poison and whole-context drain on error. The eager forward can call the
same method. This preserves `ProducedPrefix` and the existing validated readback.

These are changes to the shared native draft operator and token-routing modules,
which the m6b scope does not permit. They do not require changing the concurrently
owned Q8/Q4, embedding, or attention operators. Placing new files beneath
`native_draft_graph/` does not change Rust privacy. Bypassing the prefix validation,
using unsafe struct-layout access, or executing an extra eager forward merely to
advance its counter would violate the required execution or validation contract.

### Follow-up result

Stopped under the explicit shared-module blocker alternative. No flag, graph,
suffix hook, op check, NVPTX entry, or assembly site was added. Arithmetic and
runtime behavior are unchanged; EXACT remains the required class, not a measured
graph-equivalence result. `MESH_SPECIALIZE_MTP_DRAFT_GRAPH` is still not parsed.
The requested default remains off for a future implementation.

Local validation is source inspection on Darwin arm64 and documentation
whitespace validation. Contract steps 1-4 were not run under the blocker
alternative; steps 5-6 do not apply because neither xtask nor NVPTX changed.
There are no changed Rust files to lint, and no claim that base Linux Clippy
passes. No GPU is available locally. Carrack qualification pending.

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
