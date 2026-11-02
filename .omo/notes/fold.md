# GDN fold overlap: negative ordering evidence

Date: 2026-10-30. Base HEAD: `f001625a15851426fe10176d58c9947f4cede576`.
Decision: stop at the requested hazard gate. No overlap implementation,
selector, executable patch, benchmark runner, or build bundle was produced.
No GPU was accessed, GPU lock acquired, Cargo invoked, index changed, or
commit created. This is a source-level ordering finding, not a reproduced
GPU race or a performance result.

The native draft and teacher arithmetic do not read target GDN state, and
their writes do not alias the fold's saved inputs. However, waiting only at
the next verify's first GDN consumer is insufficient for the existing
diagnostic round path. That path copies the entire target state before it
calls any target forward. The copy reads the fold outputs without an
explicit dependency on the fold stream. The user required stopping if any
hazard exists, so the candidate was not implemented.

## Missing ordering edge

Paths in this section are relative to `crates/mesh-specialize/src/kernels/cuda/`.

1. `stream_forward/speculation/decode.rs:622-638` enqueues the partial-accept
   fold. It writes target recurrent state and convolution history.
2. `decode.rs:647` teaches the accepted rows. The final teacher hidden row
   and proposal become the next seed through `write_cache` at lines 787-817.
   Teacher output completion is not fold completion.
3. The next `round` runs `propose` at line 541, then, when
   `MESH_SPECIALIZE_BOUNDARY_VERIFY_DIAGNOSTIC=on` selects that round,
   `state.target.fork(self.context)` at line 550. This precedes both the
   diagnostic serial forwards and the real verify at lines 560 and 571-589.
4. `resident_model.rs:76-80` delegates the fork to
   `resident_state.rs:106-123`, then `resident_state/backing.rs:277-295`.
   Dense state copies its whole arena. Paged state copies every mapped range.
   These ranges include the target GDN recurrent state and history.
5. The dense copy reaches `driver.rs:494-520`, `cuMemcpyDtoD_v2`. There is
   no producer-stream event wait or explicit context drain in that chain.
   The proposed E2 wait inside verify would occur after this reader.
6. Draft-chain readback does not supply the missing edge.
   `resident_native_mtp_forward/device_tokens.rs:160-167` downloads the
   chain on the legacy stream. `native_draft_graph/mod.rs:179-184` orders
   graph writes to that legacy stream, not fold writes. Successful
   `propose_suffix` disarms its error drain at `decode/suffix.rs:133-136`.
   `resident_greedy.rs:51-65` explicitly documents that ordered selection
   leaves the target fold running. Cursor observations in
   `prefill_boundary_check/capture.rs:87-104` are host-only, not drains.

The conflicting accesses are therefore:

```text
fold side stream: W target.{gdn recurrent, convolution history}
legacy copy path: R target.{gdn recurrent, convolution history} -> checkpoint
verify stream:    wait(E2) -> GDN consumer
```

The third operation cannot order the second after the first. This does not
assert that a 0.173 ms fold usually outlasts the roughly 2 ms draft chain.
Relative durations are not a happens-before proof. Incidental allocation
synchronization is also not an explicit ownership contract to rely on.
The existing asynchronous baseline has the same unproven diagnostic edge;
this finding is not evidence that the normal inference path races.

## Fold access inventory

Host binding: `stream_forward/gdn_record/fold.rs:66-90,155-181,185-239`.
Device implementation: `kernels/nvptx/gdn_replay.rs:399-505`, relative to
`crates/mesh-specialize/`.

For each of 48 GDN layers, the table contains exactly these eight addresses.
The fold reads the table itself, and its scalar row/shape arguments are
passed by value. Dimensions below are the Qwen 27B configuration, with
maximum recorded row count five.

| Buffer | Access | Type and extent per layer |
| --- | --- | --- |
| `k` | R | FP32 `[5,16,128]`, reads only accepted rows |
| `decay` | R | FP32 `[5,48]`, reads only accepted rows |
| `delta` | R | FP32 `[5,48,128]`, reads only accepted rows |
| `pre_state` | R | FP32 `[48,128,128]` |
| `recurrent` | W | Persistent target FP32 `[48,128,128]` |
| `pre_history` | R | BF16 `[3,10240]` |
| `qkv` | R | BF16 `[5,10240]`, reads required accepted suffix |
| `history` | W | Persistent target BF16 `[3,10240]` |

The only global stores in `fold_batched` are `state.write` at line 477 and
`history.write` at line 500. The saved records live in `GdnRecord.buffer`,
with per-layer offsets from `gdn_record.rs:145-184`. The fold does not write
verify exports, target hidden rows, token slots, KV caches, or draft scratch.
The per-layer alternative copies `pre_state` into `recurrent`, replays
there, then copies history from `pre_history`/`qkv`; its persistent write
set is the same, but it reads and writes `recurrent` during replay.

The next recorded verify overwrites the record inputs. Its history and
recurrent consumers must wait for fold completion, as must any state
snapshot and any cleanup that releases their owners. The v2 convolution
reads live history and writes `pre_history`/`qkv`; the record recurrence
reads live recurrent state and writes `pre_state`/`delta`/`k`/`decay`.
See `gdn_record/verify_v2.rs:86-137` on HEAD; the local gdn candidate adds
prepare dispatch without changing this ownership.

## Native recursive graph access inventory

These are the complete named program buffers from `native_draft_graph/`.
R/W denotes access over the whole chain, not simultaneous access in one
kernel. All are independently allocated by `program.rs:43-57` and retained
by `DraftGraph`; none is a target arena or record slice.

| Buffers | Access and producer/consumer |
| --- | --- |
| `positions` | Host W, step copy R |
| `past` | Position copy W; preparation, append, attention R |
| `token` | Chain ID copy W; embedding R |
| `input` | Seed/previous hidden copy W; hidden norm R |
| `hidden` | Final norm W; next step copy and Q4 head R |
| `gathered` | FP8 embedding gather W; embedding norm R; absent for direct BF16 table |
| `norm_residual`, `norm_raw` | Norm scratch W, overwritten by later norms |
| `embedding`, `hidden_norm` | Norm W; concatenation R |
| `concat` | Concatenation W; FC R |
| `fc` | FC W; input norm and residual norm R |
| `input_norm` | Norm W; QKV projection R |
| `qkv` | QKV projection W; column gathers R |
| `query_gate`, `key`, `value` | Gather W; Q/K preparation or KV append R |
| `query`, `prepared_key` | Preparation W; attention or KV append R |
| `query_normalized`, `query_raw`, `key_normalized`, `key_raw`, `key_gate` | Preparation diagnostics W |
| `gate` | Query preparation W; attention gate R |
| `split` | Attention partial W; reducer R |
| `attended` | Reducer W; gate R |
| `attention_raw` | Reducer diagnostic W |
| `gated` | Attention gate W; output projection R |
| `projected` | Output projection W; residual norm R |
| `post_residual` | Residual norm W; final residual addition R |
| `post_norm` | Residual norm W; MLP gate/up R |
| `gate_up` | MLP projection W; SiLU multiplication R |
| `activated` | SiLU multiplication W; down projection R |
| `down` | Down projection W; residual addition R |
| `sum` | Residual addition W; final norm R |
| `logits_raw` | Q4 diagnostic W |
| `logits` | Q4 head W; greedy tiles R |
| `greedy_partials` | Greedy tiles W; finish R |
| `record` | Greedy finish W; remap and chain copy R |
| `result_id`, `result_flag` | Remap W; chain copy R |

External bindings are also explicit:

- Read-only weights: target embedding table and FP8 scales; native embedding,
  hidden, input, query, key, post-attention, and final norm weights; FC,
  QKV, attention-output, MLP gate/up and down Q8 codes/scales; proposal Q4
  parent and head row map; identity row map; proposal-to-target map;
  RoPE cosine/sine tables. No weight buffer is a mutable state allocation.
- Draft session state: BF16 `mtp.attention.k` and `mtp.attention.v`, or
  FP8 codes at those names plus `k_scale`, `v_scale`, `k_status`, and
  `v_status`. Append writes the current rows; attention reads K/V and
  scales through the current position. Status planes are append outputs.
  `resident_mtp.rs:219-227` allocates a KV-only layout, not the target's
  GDN layout.
- TokenChain: preceding ID lane R; destination record/ID/flag lanes W.
  Each slot is 32 bytes, of which 24 are defined. Reserved bytes are neither
  written nor decoded. See `device_tokens.rs:38-50` and
  `native_draft_graph/capture.rs:51-82`.
- Seed hidden buffer: copy R at `native_draft_graph/mod.rs:122-127`.

Source coverage: `native_draft_graph/{mod,program,stem,attention,output,capture}.rs`.

## Eager draft and teacher access inventory

The teacher calls `verify_hidden(rows)` to borrow an independently allocated
prefix export, then target-final RMS normalization, then the same native
draft block. It does not run a target GDN block or take target state as a
native forward argument. `verify.rs:120-165` copies the prefix before the
completed verify returns. The fold does not write that export.

The eager path uses the same external read-only weights, RoPE tables,
proposal map and separate draft KV planes as above. Its complete temporary
buffer families are:

| Stage | Reads | Writes |
| --- | --- | --- |
| Target-hidden normalization for teacher | Verify prefix export, target final norm, uploaded identity row IDs | BF16 residual and normalized hidden, FP32 raw norm scratch |
| Embedding | Host token-ID buffer or chain ID; embedding table/scales; row map; embedding norm | Optional gathered BF16 rows, residual, normalized rows, raw norm scratch; host ID uploads overwrite only legacy-stream ID storage |
| Hidden norm and FC stem | Target-normalized/previous draft hidden, hidden norm, embedding-normalized rows, identity IDs, Q8 FC codes/scales, input norm | Hidden-normalized rows, norm residual/raw scratch, concatenated rows, FC output, input-normalized rows |
| QKV and preparation | Input-normalized rows, Q8 QKV codes/scales, Q/K norms, RoPE rows | QKV output, gathered query/gate, key and value; prepared query/key values, normalized/raw diagnostics, query gate and unused key gate |
| Attention | Prepared query/key/value, draft KV prefix and FP8 scales when selected | Current draft KV rows/scales/status, split workspace, BF16 attended output, FP32 raw attention output |
| Output projection and MLP | Attended output, query gate, Q8 projection weights, FC residual, post norm, final norm, identity IDs | Gated output, projection, post residual/norm/raw, gate/up, optional separate gate and up copies, activation, down, residual sum, final normalized hidden and norm scratch |
| Proposal | Final hidden row, optional copied last hidden row, Q4 parent, proposal row map, proposal-to-target map | Raw/BF16 logits, selector partials and record, chain record/ID/flag if routed |
| Serial teacher fallback | Each exported target hidden row, intermediate teacher hidden rows | Selected row copies, combined hidden output; proposal only for the final row |
| Cache installation | Final teacher hidden row and proposal | Owned last-row hidden copy and host seed, or device seed slot and retained hidden |

All eager temporaries are owned `Buffer` allocations. The pool reuses
discarded temporaries only in legacy-stream order; live target state,
GDN records and prefix exports remain owned and cannot be borrowed from
that free list. Source coverage includes
`resident_native_mtp_forward/{attention,attention_ops,activation}.rs`,
`execution/{rows,stem,attention_block,feed_forward,proposal}.rs`,
`resident_norm/norm.rs`, `resident_embedding.rs`,
`resident_attention_{prepare,core,draft_fp8}.rs`, and Q8/Q4 launch bindings.

KV-only `execution/wide_kv.rs:65-130` is used for non-final prompt-prefill
rows, not as a replacement for the round teacher. It reads the wide stem
output and K/V projection weights, writes K/V projection outputs, prepared
key diagnostics and draft KV cache only. It never receives GDN state.
Its temporary stem and window copies also have independent owners. It
cannot replace the full final teacher row, whose hidden and proposal seed
the next round. This agrees with `.omo/notes/mtpops.md`.

Thus, for ordinary draft/teacher kernel bindings:

```text
fold writes intersect draft/teacher reads = empty
fold reads intersect draft/teacher writes = empty
fold writes intersect draft/teacher writes = empty
```

Those statements do not cover the diagnostic checkpoint reader described
above. Checking only graph argument pointers would miss it.

## Baseline scheduling and scope limits

The premise that HEAD always serializes fold with draft work is not true
at the API ordering level. `fold_gdn_enqueued` runs on the target's
nonblocking stream and returns without synchronizing. Native eager teacher
work runs on the legacy stream. With the default pool on,
`synchronize_unless_pooled` is a no-op. `select_ordered` intentionally avoids
a context drain, and the next target forward is ordered behind the fold
on the same target stream. Current code already permits fold/teacher
overlap. No claim about actual measured overlap follows from this fact.
The 0.172557 ms kernel SUM row does not by itself prove the same duration
is unhidden critical-path latency.

The requested cross-stream candidate needs an E2 dependency before every
target-state reader, including diagnostic forks, and a capture join before
ending a multi-stream capture. There is no whole-round graph in this
baseline: the draft graph captures only the recursive suffix, while
acceptance and teacher remain outside it. The existing event handoff
wrapper rejects use during capture. These are implementation constraints,
not independent reasons to claim an unavoidable alias hazard.

No claim is made that overlap is impossible. The ordinary compute access
sets permit it. The specified late-wait proof is incomplete for a supported
diagnostic mode, which triggers the explicit stop instruction.

## Evidence and gates

Read-only `git rev-parse HEAD` returned the revision above. `git diff HEAD`
showed no changes in the cited round, fold, native graph, state-fork,
driver, or diagnostic files. Local companion changes in
`resident_native_mtp_forward.rs` add FC counters, and the gdn patch changes
prepare dispatch; neither changes the diagnostic ordering chain. This is
not a substitute for applying and testing a candidate against both trees.

No executable candidate exists, so fmt, lib tests, Clippy, PTX build,
`git apply --check`, bytewise off/on state comparison, racecheck, and
seven-pair BF16/FP8 benchmarks were not run. `fold.patch` and `fold-run.sh`
are deliberately absent rather than empty or no-op deliverables. The
negative hazard gate supersedes those conditional implementation gates.

Knowledge record:
`crates/mesh-specialize/KNOWLEDGE/findings/gdn-fold-overlap-negative-20261030.md`.
