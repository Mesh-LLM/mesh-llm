# MTP round host audit: what still blocks after the device pool (2026-10-11)

Status: Audit only. No code changed, nothing measured. Every µs figure below is
an estimate.

Scope: one native-MTP4 speculative round (`decode.rs::round`) with
`MESH_SPECIALIZE_DEVICE_POOL=on`, `MESH_SPECIALIZE_MTP_DEVICE_ROUND=on`,
default `MESH_SPECIALIZE_MTP_PROPOSAL_SELECT=device`, default attention profile
`split-decode`, BF16 KV. Paths are relative to `src/kernels/cuda/`.

## Driver semantics that matter here

- `Buffer::upload_at` is `cuMemcpyHtoD_v2` from pageable host memory
  (`driver.rs:541-561`). CUDA syncs the legacy stream before the copy starts, so
  every upload is a hidden drain of the draft's legacy stream.
- `Buffer::download_at` is `cuMemcpyDtoH_v2` (`driver.rs:567-587`). It is fully
  synchronous.
- `Buffer::copy_from_at` is `cuMemcpyDtoD_v2` (`driver.rs:510-535`). Per the
  CUDA docs it does not block the host, but each call is a separate driver call
  on the legacy stream (roughly 3–6 µs of host time).
- All three call `graph::ensure_driver_operation_allowed`
  (`driver.rs:517,542,568`), so none of them can be captured into a graph.
- `Context::synchronize` is `cuCtxSynchronize` (`driver.rs:425-433`). It waits
  for every stream, including the target's non-blocking stream, so it also waits
  on the enqueued GDN fold.
- `Buffer::new` with the pool on is a `RefCell` borrow plus a linear `rposition`
  over the free list (`driver_pool.rs:78-95`). There is no driver call after
  warm-up. `Buffer::drop` parks the buffer (`driver.rs:589-593`).
- `synchronize_unless_pooled` is a no-op with the pool on (`driver_pool.rs:133-138`).

## Round structure (MTP4: 4 proposals, 5 verify rows)

`decode.rs:249` round →
1. `propose` (`decode.rs:327-347`): proposal 1 comes from the cache. Proposals
   2–4 are three `Draft::forward` T1 calls (`decode.rs:335`), routed by
   `draft_adapter.rs:67-68` to `resident_native_mtp_forward.rs:178-198` →
   `forward_rows` → `execution.rs:53-54` (`run_hidden` + `proposal::run`).
2. Verify (`decode.rs:265-274`) → `verify_schedule/round_control.rs:180-219` →
   `stream_forward.rs:455-549 execute`.
3. Fold, only on partial accept (`decode.rs:297-300`) → `gdn_record.rs:530-574`.
   Enqueued, with no sync.
4. `teach` (`decode.rs:352-374`): `verify_hidden` (`verify.rs:155-165`, persistent
   buffer, no copy), `target_hidden` (one norm), then `Draft::forward` over
   `r = accepted + 1` rows. r=1 or r=5 runs one `forward_rows` block. r=2..4
   runs `forward_serial` (`rows.rs:42-98`): r blocks, and only the last one
   runs the head. Then `last_row` (`decode.rs:400-410`).

Notation: **B** is the number of draft blocks per round, 3 + (r ∈ {1,5} ? 1 : r),
so B is 4–7 and about 6 for typical acceptance. **H** is the number of proposal
heads per round, always 4 (3 from propose plus 1 from teach).

The whole draft/teacher chain is on the round critical path. Verify needs all
proposals, and the next round's first proposal is the teacher's output.

## Per-block inventory (one T1 draft block, `run_hidden`)

Hidden width is 5120, so one BF16 row is 10,240 B. Counts are per block. Multiply
by B for a round.

| Call site | Op | Bytes | /block | Critical | Removal proposal |
|---|---|---|---|---|---|
| `resident_embedding.rs:102-104` | alloc+upload (token ids) | 4·rows | 1+1 | yes | Device-side value: embedding reads the token id from the previous selector's `result` region, so the propose chain needs no host token. |
| `resident_embedding.rs:105-107` | alloc ×3 | 10240, 10240, 20480 | 3 | yes | Persistent session buffers (draft scratch arena). Drop `unrounded` from the hot path. |
| `resident_embedding.rs:167-170` (only if FP8 table, `gather`) | alloc ×2 + upload (sequential ids) | 10240; 4·rows | 2+1 | yes | Persistent identity row-id table, uploaded once. |
| `resident_embedding.rs:188` (gather) | **cuCtxSynchronize (unconditional)** | – | 0–1 | yes | `synchronize_unless_pooled`. It is the same legacy-stream pattern as the norms. |
| `resident_embedding.rs:142` | **cuCtxSynchronize (unconditional)** | – | 1 | yes | `synchronize_unless_pooled`. The pool PR missed it. In `teach` this is also what waits on the target fold. |
| `resident_norm/norm.rs:98-100` (`hidden_norm`, `input_norm`, `final_norm`) | alloc+upload (row ids 0..rows) | 4·rows | 3+3 | yes | Persistent `[0..5]` row-id buffer in `Norm` or the session. The ids are constant for a given rows value. |
| `resident_norm/norm.rs:101-103` | alloc ×3 | 10240, 10240, 20480 | 9 | yes | Persistent session buffers. |
| `resident_norm/norm.rs:133` | sync_unless_pooled | – | 3 | no-op | (done) |
| `execution/stem.rs:74,86-87` (`concatenate`) | alloc + DtoD ×2 | 20480; 2×10240 | 1+2 | yes | Embedding norm and hidden norm write straight into the two halves of one persistent FC-input buffer (pointer offset), so no copy. |
| `native_mtp_q8_fc_operator/launch.rs:239,269` | alloc; sync_unless_pooled | 10240 | 1 | yes | Persistent output. |
| `native_mtp_q8_projection/launch.rs:212` (QKV, O, gate_up, down) | alloc | 28672 / 10240 / 69632 / 10240 | 4 | yes | Persistent outputs. |
| `native_mtp_q8_projection/launch.rs:266` | **cuCtxSynchronize (unconditional)** | – | 4 | yes | Same as the FC launch: sync only on launch error, `synchronize_unless_pooled` otherwise. This is the largest remaining sync count. |
| `attention_ops.rs:76,91-92` (`query_then_gate`) | alloc + DtoD ×2·rows | 24576; 2×12288 | 1+2 | yes | Two-pointer prepare kernel (query base + gate base), or a persistent buffer with one strided copy enqueued on a stream. |
| `attention_ops.rs:31,58 → 125,134` (key, value `select_rows`) | alloc + DtoD ×rows, twice | 2048 each | 2+2 | yes | For T1 the slice is contiguous: pass `qkv + 6144·2` and `qkv + 13312·2` as views, so no copy. For T5 use a strided kernel argument. |
| `attention_ops.rs:32-34,139-154` (RoPE) | host table build + alloc+upload ×2 | 64·rows each | 2+2 | yes | Precomputed device RoPE table addressed by `past`, the way `stream_forward.rs:699-740` (`Rope::new`/`cos`/`sin`) already does. |
| `resident_attention_prepare.rs:112-115` (query, key) | alloc ×4, twice | ~12 KiB / ~2 KiB each | 8 | yes | Persistent buffers. `normalized` and `unrounded` are diagnostic only and are dropped right away (`:159-160`). |
| `resident_attention_prepare.rs:158` | sync_unless_pooled | – | 2 | no-op | (done) |
| `resident_attention_split.rs:34` (via `resident_attention_core.rs:79`) | alloc (split workspace) | rows·24·slots·1032 (MB scale) | 1 | yes | Persistent per-session workspace sized by `attention_v2_plan::persistent_workspace_bytes(5, capacity)`. The target already does this. |
| `resident_attention_core.rs:94-95,149` | alloc ×2; sync_unless_pooled | 12288; 24576 | 2 | yes | Persistent buffers. |
| `resident_native_mtp_forward/activation.rs:25,44` (attention gate, SiLU-mul) | alloc; sync_unless_pooled | 12288; 34816 | 2 | yes | Persistent buffers. |
| `resident_norm/norm.rs:156-158,188` (`post_attention_norm.add`) | alloc ×3 | 10240, 10240, 20480 | 3 | yes | Persistent buffers. |
| `execution/feed_forward.rs:25 → 60-61,69-70` (`split_gate_up`) | alloc ×2 + DtoD ×2·rows | 2×34816 | 2+2 | yes | For T1, gate is `combined[0..]` and up is `combined[34816..]`: pass views to `silu_mul`. For T5, give `silu_mul` a row stride. |
| `resident_norm/norm.rs:240,258` (`residual_add`) | alloc | 10240 | 1 | yes | Persistent buffers. |

Per block: about 46 `Buffer::new`, **6 uploads** (7 with FP8 gather), **9 DtoD
copies** at T1, and **5 unconditional `cuCtxSynchronize`** (embedding plus 4×Q8).

## Proposal head and selection (per head, H = 4 per round)

| Call site | Op | Bytes | /round | Critical | Removal proposal |
|---|---|---|---|---|---|
| `execution/proposal.rs:16 → 61-62` | alloc + DtoD (last row) | 10240 | 4+4 | yes | At T1 the last row is the whole buffer: pass `&hidden` straight through. At T5, pass a pointer offset. |
| `native_mtp_q4_operator/resident/launch.rs:238-244` | host build of 131,072-entry row map | 524,288 | 4 | yes | **Persistent.** `:200` already proves `source_rows == 0..131072`, so the map is the identity. Build and upload it once per `ResidentNativeMtp` (or drop the indirection with an identity kernel variant). |
| `native_mtp_q4_operator/resident/launch.rs:245-246` | alloc + **upload 512 KiB** (implicit legacy-stream sync) | 524,288 | 4+4 | yes | Same as the row above. |
| `native_mtp_q4_operator/resident/launch.rs:247-248` | alloc ×2 (raw f32, logits) | 524,288; 262,144 | 8 | yes | Persistent buffers owned by the native `Model`. `raw` is never read on this path. |
| `native_mtp_q4_operator/resident/launch.rs:280` | sync_unless_pooled | – | 4 | no-op | (done) |
| `resident_greedy.rs:93 → resident_workspace.rs:183,178` | **cuCtxSynchronize** (`step.complete`) | – | 4 | yes | Keep the token on the device. Embedding reads it (see the first block row). Download all 4 proposals in one batch before verify, or copy them DtoD into the target's ingress/token slot. |
| `resident_greedy.rs:94 → resident_workspace.rs:103-108` | **download 16 B** | 16 | 4 | yes | Batched readback: one download of 4×16 B after the last proposal. |
| `execution/proposal.rs:30,66-75` | download 262 KiB (host-select mode only) | 262,144 | 0 | – | Not on the default path. |

## Teacher-only and serial-path extras

| Call site | Op | Bytes | /round | Critical | Removal proposal |
|---|---|---|---|---|---|
| `resident_native_mtp_forward.rs:175` → `norm.rs:98-103,133` (`target_norm`) | alloc+upload row ids, alloc ×3 | 4·r; 10240·r ×2, 20480·r | 1 upload, 4 alloc | yes | Persistent row ids and buffers (as for the block norms). |
| `execution/rows.rs:63 → 145-146` (`select_row`, r=2..4) | alloc + DtoD | 10240 | r | yes | Pass a pointer offset into `target_hidden` (a contiguous row), so no copy. |
| `execution/rows.rs:110,115,122` (`combine_last`) | alloc + DtoD ×r | 10240·r; r×10240 | 1+r | yes | Each serial block writes its hidden straight into row k of a persistent `[5, 5120]` buffer. Only `last_row` is ever consumed (`decode.rs:371`), so the combine can go entirely. |
| `decode.rs:371,400-410 → resident_speculation.rs:663-664` (`last_row`) | alloc + DtoD | 10240 | 1+1 | yes | View of the last row, or keep the persistent last-row buffer named above. |
| `decode.rs:343` (`previous = output.hidden`) | none (move) | – | – | – | – |

## Target side (verify, fold)

| Call site | Op | Bytes | /round | Critical | Removal proposal |
|---|---|---|---|---|---|
| `stream_forward.rs:486,565` (eager) or `verify_graph_exec.rs:124,77` (graph) | `cuMemcpyHtoDAsync` pageable tokens/ingress | 20 B / ingress | 1 | yes | Pinned host ingress, or a DtoD from the draft's proposal records (needs the device-token chain). |
| `stream_forward.rs:536` or `verify_graph_exec.rs:127` | `cuStreamSynchronize` (target stream) | – | 1 | yes | Required while the decision is host-read. Could become an event the draft waits on once the decision feeds the draft on the device. |
| `verify_schedule/round_control.rs:231` | download control block | 16 | 1 | yes | Already minimal. Could be merged with the proposal batch readback (see the last section). |
| `round_control.rs:243,254-257` (check mode); `verify.rs:170` (device round off) | download greedy records | 80 | 0 (on) / 1 (off) | yes when active | Keep `on` as the production mode. |
| `verify.rs:137-148` (`enqueue_verify_export`) | DtoD ×5 on target stream (in-graph) | 153,600 total | 5 (device) | device only | None needed. These run in the stream with no host sync. |
| `gdn_record.rs:563-568` (`fold_gdn_enqueued`) | enqueue only | – | 0–1 | overlaps | Gets no overlap in practice: the teacher's first `cuCtxSynchronize` (`resident_embedding.rs:142`) waits on it. Switching that site to `unless_pooled` lets the fold overlap the teacher. |
| `stream_forward.rs:540-541` (`kv_fp8.check_encode_status`) | FP8 KV only | – | 0 (BF16) | – | Out of scope. |
| `round_control.rs:99,108` (`enable_device_round`); `gdn_record.rs:495`; `verify_graph_exec.rs:145` | sync/upload | 64 | once per decode / on rebind | no | – |

Not on the native round path: `resident_attention_gate.rs:25-28,99` (the native
draft uses `activation.rs::attention_gate`), `resident_mtp.rs:175,325-395` and
`draft_adapter.rs:37-42,85-103` (Legacy draft, or >5 rows, which is prefill only).

## Round totals (B ≈ 6, H = 4, T1 blocks)

| Category | Count per round |
|---|---|
| Unconditional `cuCtxSynchronize` | 5·B + H ≈ **34** (embedding 6, Q8 24, selector 4) |
| Pageable HtoD uploads (each an implicit legacy-stream sync) | 6·B + H + 1 ≈ **41**, of which 4 are 512 KiB row maps (2 MiB/round) |
| DtoH downloads | H + 1 = **5** (4×16 B selector, 16 B control) |
| `cuMemcpyDtoD_v2` driver calls | 9·B + H + (2r+1) ≈ **65** |
| `Buffer::new` (pool hits) | ≈ 50·B ≈ **300** |
| Target stream syncs | **1** (verify), plus the final drain once per decode |

Earlier findings put draft plus teacher at about 5–6.5 ms per round
(`stream-mtp-draft-async-20261010.md`, `stream-mtp-device-proposal-20261010.md`).
The weight-bandwidth floor of one T1 block plus head is roughly 450 µs at
RTX 5090 bandwidth (FC 52 MB, QKV 73 MB, O 31 MB, gate_up 178 MB, down 89 MB,
Q4 head 335 MB). So about 40% of each block is host serialization.

## Ranked changes most likely to cut round latency

The estimates assume each `cuCtxSynchronize` or implicit upload drain costs
10–15 µs of GPU bubble plus host time, and each DtoD driver call costs 3–6 µs.
Measure each with the alternating-order `spec.sh` A/B before trusting it.

1. **Make the Q8 projection success path pool-aware.** This removes about 24
   context syncs per round. Estimated saving: **~250–350 µs/round**.
   - Change `request.context.synchronize()` at `native_mtp_q8_projection/launch.rs:266`
     to the same `if launch.is_ok() { synchronize_unless_pooled() } else { synchronize() }`
     pattern used at `native_mtp_q8_fc_operator/launch.rs:268-272`.
   - Do the same at `native_mtp_q8_projection/launch.rs:16`, if that path is shared.
   - Files: `native_mtp_q8_projection/launch.rs`.

2. **Build and upload the identity Q4 row map once, and keep the head buffers.**
   This removes 4 host loops over 131,072 entries plus 4 uploads of 512 KiB
   (each an implicit sync) and 12 allocations per round. Estimated saving:
   **~200–350 µs/round** (host loop ~30–60 µs, pageable 512 KiB HtoD ~25–40 µs,
   plus the drain, ×4).
   - Store `rows` (and `raw`/`logits`) in a `RefCell` scratch on `ResidentNativeMtp`
     or on the native `Model`, created lazily at first use.
   - Files: `native_mtp_q4_operator/resident/launch.rs` (`run_device_input`,
     `:233-248`), `resident_native_mtp_forward.rs` (`Model` field) or
     `resident_native_mtp.rs`, `resident_native_mtp_forward/execution/proposal.rs:17-23`.

3. **Replace the per-block small uploads with persistent device tables.** This
   removes about 5 of the 6 uploads per block (≈30 per round): norm row ids
   (×3 plus the teacher norm), RoPE cos/sin (×2), and gather sequential ids.
   Estimated saving: **~250–400 µs/round**.
   - Norm row ids: a persistent `[0,1,2,3,4]` u32 buffer per `Norm` (or shared
     on the model). `rows` selects a prefix.
   - RoPE: one device `[cos | sin]` table over `capacity` positions, addressed
     at `past`, mirroring `stream_forward.rs:699-740`.
   - Files: `resident_norm/norm.rs` (`run`, `:98-100`),
     `resident_native_mtp_forward/attention_ops.rs` (`prepare` `:32-34`,
     `upload_words` `:139-154`), `resident_native_mtp_forward.rs` (holds the
     table), `resident_embedding.rs:167-170`.

4. **Replace the slicing DtoD copies with device views.** At T1 every one of
   these slices is contiguous: key, value, the gate and up halves, the proposal
   last row, the serial `select_row`, `combine_last`, and the decode
   `last_row`. Only `query_then_gate` and `concatenate` need real work (a
   two-pointer kernel argument, or norms writing into halves of one FC-input
   buffer). This removes about 50–60 driver calls per round. Estimated saving:
   **~150–300 µs/round**.
   - This needs a non-owning `DeviceView { pointer, bytes }` accepted wherever
     `&Buffer` is read. `resident_workspace::DeviceRegion` is a precedent.
   - Files: `resident_native_mtp_forward/attention_ops.rs`,
     `resident_native_mtp_forward/execution/feed_forward.rs`,
     `resident_native_mtp_forward/execution/stem.rs`,
     `resident_native_mtp_forward/execution/proposal.rs`,
     `resident_native_mtp_forward/execution/rows.rs`,
     `stream_forward/speculation/decode.rs:400-410`,
     `resident_speculation.rs:641-666`, plus the input signatures of
     `resident_attention_prepare.rs`, `resident_native_mtp_forward/activation.rs`
     and `resident_norm/norm.rs`.

5. **Keep the draft token chain on the device and batch the readback.** The
   embedding takes its token id from the previous selector's `result` region,
   and `resident_embedding.rs:142` becomes `synchronize_unless_pooled`. The
   proposals are read in one 4×16 B download before verify, and the teacher no
   longer waits on the target fold. This removes about 3 selector context syncs,
   3 downloads, about 6 embedding syncs and 3 id uploads per round, and lets the
   fold overlap the teacher's first ops. Estimated saving:
   **~150–250 µs/round**.
   - Files: `resident_greedy.rs` (`select`/`inspect`: a lease without
     `complete`, with the result kept in a persistent buffer),
     `resident_workspace.rs:183-195`, `resident_embedding.rs:86-149` (a
     device-pointer token input variant),
     `resident_native_mtp_forward/execution/proposal.rs:24-28`,
     `resident_speculation/draft_adapter.rs`, `stream_forward/speculation/decode.rs:327-347`.

Together, 1–5 cover about 1.0–1.6 ms of the ~5–6.5 ms draft plus teacher time
per round. Change 1 is a single-line edit. Change 2 is local to one function and
its owner. Changes 3–5 touch the shared resident modules that the trials also
use, so keep the trial (host-select, `with_host_selection`) path producing the
same logits.

What is still left after these: about 300 pool-served `Buffer::new` calls per
round (host only, around 0.5 µs each) and the eager launch count. The next step
beyond that is the change the draft-async finding already named: run the T1
draft block inside a captured graph on the target's stream. That needs every
buffer above to be persistent, which is why 2–4 come first.

## Results (2026-10-11)

Fix #1 (Q8 projection and embedding drains use `synchronize_unless_pooled`) landed in
2f859dba9. Fixes #2 and #3 (resident identity Q4 row map, native-MTP norm row ids and
gather ids reuse that map) landed in 39f4ef6044. Device RoPE tables (attention_ops.rs
`upload_words`) and slicing DtoD copies are still open.

MTP4, OUT=256, `MESH_SPECIALIZE_DEVICE_POOL=on`, tok/s:

| Arm | pg19-512 | story-128 | md5 |
| --- | --- | --- | --- |
| before fix #1 | 121.7 | 94.8 | b6696b46 / 2ccc9624 |
| fix #1 | 124.85 | 97.76 | b6696b46 / 2ccc9624 |
| fixes #1-#3 | 127.7 | 99.8 | b6696b46 / 2ccc9624 |
| fixes #1-#3, FP8 KV | 132.5 | 95.2 | d81b91ac / 8af72369 |
| fixes #1-#3, pool off | 119.7 | 92.4 | b6696b46 / 2ccc9624 |

Tokens are unchanged; acceptance 0.5455 / 0.3647 (BF16). NInfer: 196.9 / 150.8.
Evidence: KNOWLEDGE/evidence/mtp-resident-maps-20261011/.

## Device slicing and resident RoPE (2026-10-11)

Commits 09d2c308e (resident RoPE tables), b57e4196f (paired gate/up SiLU),
961621284 (device column gather for attention slices) and 9f3288909 (device stem
concat) remove the per-call RoPE upload and the per-row synchronous DtoD copies
from the draft forward. MTP4 OUT=256, pool on, after the fused-record defaults:

| Arm | pg19-512 | story-128 | md5 |
| --- | --- | --- | --- |
| w9 (before) | 160.04 | 113.20 | 283e9005 / b3f8ab76 |
| w10 pool | 160.53 | 113.25 | 283e9005 / b3f8ab76 |
| w10 FP8 KV | 154.27 | 109.84 | 54eaabf4 / c4f81843 |
| w10 paired SiLU off | 160.41 | — | 283e9005 |

Token-identical, no measurable throughput change. The draft op chain is no longer
limited by these copies; the round is dominated by the five-row verify forward.
Evidence: KNOWLEDGE/evidence/mtp-host-slicing-20261011/.
