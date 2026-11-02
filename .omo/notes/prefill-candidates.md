# Prefill candidates settled, 2026-10-29

## Recommendation

Run the existing `MESH_SPECIALIZE_FP8_SWIGLU_TMA=off` versus `bulk` comparison,
not a new draft kernel. The source default still selects cp.async at 2048 rows,
and Bulk has retained operator, NLL, identity, and seven-pair performance evidence.
No default was changed. The prepared parent-only runner is
`.omo/notes/prefill-cand-ab.sh`; it has not been executed on GPU0.

The MTP discrepancy is real, but there is no small host scheduling fix that
turns it into an exact whole-chunk tiled GEMM. FC and each K/V slice already
process the whole chunk in one launch. Their CTAs independently recompute
five-row windows. Replacing that arithmetic with the existing wide entries is
not exact, and prior trials rejected that direction. The exact C8 copy pipeline
already exists, remains inactive/unqualified, and retains five-row geometry.

All Rust paths below are relative to `crates/mesh-specialize/`. NInfer paths are
relative to Carrack `/home/ndizazzo/dev/oss/ninfer-dev-2c94555b`, supplied pin
`2c94555b8a74c3feff25df8a50b767c22961e559`. Its named source files were copied
read-only to local scratch for inspection; no NInfer source was added to this repo.
Historical numerical evidence is distinguished from the current source selection.

## A. FP8 SwiGLU selection

The actual source chain is:

* `src/kernels/cuda/stream_forward/fp8_swiglu_prefill.rs:20-30,54-80,108-167`:
  `MESH_SPECIALIZE_FP8_SWIGLU_PREFILL_SCHEDULE` defaults to `ninfer` (not
  `split`), admitting rows 9..2048, N17408 output channels, K5120. Both weights
  must be FP8. Input is quantized once, then fused gate/up/SwiGLU launches.
* `src/kernels/cuda/stream_forward/fp8_swiglu_prefill_tma.rs:26-37,39-41,77-83,114-120,156-177`:
  `MESH_SPECIALIZE_FP8_SWIGLU_TMA` defaults to `off`; `on` is the old
  64-token/128-weight-row three-stage experiment, **not** Bulk.
  `MESH_SPECIALIZE_FP8_SWIGLU_MMA` defaults to `mxf8` (alternative `legacy`).
  TMA off creates no TMA handle, so the fallback symbol is
  `fp8_a8_swiglu_prefill_mxf8`, grid `[8704,1,1]`, 256 threads at T2048.
* `bulk` admits 193..2048 and selects
  `fp8_a8_swiglu_prefill_tma_t128r256`, always unit-scale block-scaled mxf8.
  It uses 128 tokens, 256 total gate/up weight rows (128 output channels),
  two stages, 99,392 dynamic shared bytes, grid `[2176,1,1]`, 256 threads.
  Below 193 rows it falls back to cp.async. Neither the canonical-target-off
  setting nor a shape at 2048 silently enables it.

NInfer `src/ops/linear/swiglu/fp8/shapes/n34816_k5120/a8.cu:8-10,13-14,34-39`
selects `Bulk` above 192 rows:

```text
Fp8A8TmaSplitKSchedule<
  Fp8A8TmaMmaSchedule<128,256,128,2,4,2,1>,170,4,8>
```

Its workspace reserves partials above 256 rows. Our Bulk matches the main tile
family, not the entire NInfer wave-tail split-K schedule. The existing generic
FP8 split-K path cannot be substituted for fused SwiGLU: its dense partial
reduction has a linear epilogue and different accumulation order. See
`KNOWLEDGE/findings/fp8-swiglu-bulk-20261023.md:42-47`.

### Existing Bulk qualification, not a new claim

`KNOWLEDGE/findings/prefill-lanes-qualification-20261023.md:35-50,62-134,215-219`
supersedes the earlier implementation note's GPU-NOT-RUN status:

* Operator at rows 193/512/2048: all passed, zero bit mismatches, zero outside
  one BF16 ULP; 210 registers, zero local bytes.
* Selection 10/10 over the batch; all BF16 identity cells matched, including
  512/8K/32K and MTP1/MTP4. P3 Bulk was operator- and end-to-end-identical.
* Batch NLL, 49,148 scored tokens: BF16 on/off +0.000%, top-1 1.000,
  NLL 1.61415 versus NInfer 1.62057, deterministic logits, PASS. FP8 combined
  flags +0.011%, top-1 0.981, NLL 1.61478 versus 1.62086, deterministic, PASS.
  The FP8 number is combined P1/P2/P3 evidence, not isolated Bulk NLL.
* Isolated seven AB/BA pairs on the historical fastest stack, 256 outputs:
  target-prefill on/off 0.978 [0.978,0.979] FP8 8K,
  0.977 [0.976,0.977] BF16 8K; 0.983 at both 32K cells.
  Full-request ratios 0.993/0.994 at FP8/BF16 8K, rounds unchanged.
  The old 32K FP8 SwiGLU subtotal fell 189.3 to 133.1 ms (NInfer 137.0).

These are qualification for the retained flag, not a measurement on today's
default stack. The old `on` TMA experiment was negative; its result must not
be applied to `bulk`. Stage-3 aggregate profiles explicitly used Bulk, so their
near-parity FP8 family totals do not establish that today's default uses it.

## B. Draft prompt FC/KV scheduling

`src/kernels/cuda/stream_forward/speculation/decode/draft_prefill.rs:67-90,112-127,145-173,175-233`
defaults to batched, wide width 2048, KV-only on. It leaves a final 1..5-row full
forward tail. At 8192 rows, `wide_head` is 8190: wide calls are
2048+2048+2048+2046, followed by two tail rows, rather than four identical
2048-row history calls. At 2048 rows it is 2045 plus a three-row tail.
`draft_prefill/wide_q8.rs` defaults the legacy wide override off.

`src/kernels/cuda/resident_native_mtp_forward/execution/wide.rs:171-201,245-300`
runs embedding, hidden norm, concat, FC, input norm. At five or more rows it
calls `run_device_input_scheduled` **once**, not once per five rows.
`src/kernels/mtp_q8_prefill_schedule.rs:49-79,82-121` defaults both selectors
to Window: FC `native_mtp_q8_sliced_k_fc_c8`, grid `[320,ceil(T/5),1]`,
256 threads, hence 131,200 FC CTAs at T2048. T1 uses C4.

`src/kernels/cuda/resident_native_mtp_forward/execution/wide_kv.rs:70-125,129-145`
calls that same stem, then launches K and V separately under Window, prepares
the key (norm/RoPE), and appends both cache planes. Each projection is one
whole-chunk launch for rows >=5. `native_mtp_q8_projection/launch.rs:191-205,240-281`
uses grid `[64,ceil(T/5),1]` for each K/V slice, 26,240 CTAs each at T2048;
`native_mtp_q8_projection.rs:173-197` fixes 1024 rows and the T5 slice entry.
Only the sub-five-row fallback loops over individual T1 rows.

`kernels/nvptx/native_mtp_q8_sliced_k_fc.rs:36-85,88-124,127-170` defines the
exact FC arithmetic: eight warp splits, 20 K512 iterations, two K16 MMAs per
G32 dot, FP32 scale FMA, and ordered paired-split reduction. Each split visits
`512*i + 64*warp + 32*group`. Reduction is
`(((p0+p1)+(p2+p3))+(p4+p5))+(p6+p7)`, then BF16 RNE. Its grid-y rebasing
selects five token rows; changing the grid to one y tile alone loses outputs.

### Alternatives and retained outcomes

| Alternative | What changes | Recorded result |
| --- | --- | --- |
| `MTP_Q8_FC_PREFILL=r64t128`, `MTP_Q8_KV_PREFILL=c128-pair`, or legacy `MTP_DRAFT_PREFILL_WIDE_Q8=on` (all names have `MESH_SPECIALIZE_` prefix) | FC `[80,ceil(T/128),1]`, paired KV `[64,ceil(T/128),1]`; different reduction | `findings/mtp-draft-prefill-wide-q8-20261022.md:77-120`: K tolerance failed even after the retained two-step bound; T2048 synthetic wide ~9 ms versus window ~6.9 ms; BF16 8K draft +26.7%. Negative, no further bound relaxation. |
| `MTP_Q8_FC_PREFILL=r64t128-k64` | Two G32 stages/reused fragments; exact to old R64, **not C8** | `findings/mtp-fc-k64-staging-20261025.md:3-11,70-85`: operator passes dyadic fixtures; two pairs draft ratio 1.3758, request 1.0140, short IDs equal. Memcheck/synccheck clean; racecheck incomplete. Negative. |
| `MTP_Q8_FC_PREFILL=vector-2048` | Whole 128-token tile, T2048 only; changed accumulation | `evidence/parity4-20261025/draft-fc-next-batch-20261026.md:49-76`: 8K draft 29.26-29.62 to 18.25-18.49 ms; 256 target IDs retained, acceptance changed; FP8 93 to 94 rounds. Focused sanitizer pass does not qualify model quality/performance. |
| C8 two-slot pipeline | Same five-row geometry and existing `consume`/`reduce_store`; stage next K512 tile before consuming current one | `kernels/nvptx/native_mtp_q8_sliced_k_fc/pipeline.rs:23-83` already implements it. `evidence/parity4-20261025/fc-c8-captured-stem-checkpoint.md:28-46`: corrected native gates passed, GPU result absent, inactive/unqualified. No production parser spelling for it exists in the inspected selector. |
| `MTP_DRAFT_PREFILL_FUSED=on` | Interleaves unchanged draft chunks with target chunks; does not widen FC | `findings/mtp-draft-prefill-fused-20261023.md:14-45`, superseded by `findings/fix-wave-qualification-20261023.md:209`: EXACT, identity 12/12; neutral request ratios 1.0001 to 0.9998. Moving bulk work into `prefill_seconds` is not a speedup; compare prefill plus draft-prefill. |

### Pinned NInfer structure and exact-change decision

The old name `mtp_prefill_chunk` is represented at this pin by
`src/models/qwen3_5/execution/mtp.cpp:242-267`, `mtp_history`, carrying
`nvtx::Name::PrefillMtpChunk` at line 252. It calls whole-column `mtp_stem`
(:78-107): embedding, embedding/conditioning RMS norms, feature concat,
input projection, input norm. Then paired K/V projection, key norm, RoPE,
cache-prefix append. It does not run Q/attention/MLP for these history rows.
FC dispatch `src/ops/linear/projection/q8/shapes/n5120_k10240.cu:29-41`
uses sliced schedules through 48 tokens, then R64T128.

The measured four history ranges total 6.0527/6.0634 ms BF16/FP8, with
FC 4.533/4.541 and paired KV 1.213/1.215 ms, as recorded in
`.omo/notes/prefill-gap.md`. Our historical 29-30 ms is a separate bundle's
draft timer, not a new matched default capture. NInfer has only 1280 FC CTAs
per 2048-row chunk versus our 131200, but that alone is not an exact kernel
substitution. The NInfer Q8 implementation also rounds scaled weights to BF16;
`findings/mtp-fc-k64-staging-20261025.md:22-36` documents that distinction.

There is no missing exact one-pass **host** change: it already exists. A new
wider device tile could in principle retain eight split chains and their exact
reduction independently for every token, but needs new fragment mapping,
staging, resource and device-bit qualification. That is not a small selector
change, nor does an existing wide entry satisfy it. The smallest already-written
exact experiment is the C8 copy pipeline, which does not satisfy whole-chunk
tile reuse and is awaiting its own qualification. Do not duplicate or enable it
under this task. No Rust/kernel patch or fresh HEAD archive was needed.

## Prepared experiment and validation

Run on Carrack only when the parent may use GPU0:

```bash
EVIDENCE_ROOT=/data/parity4-evidence-20261025/prefill-cand-ab-UNIQUE \
  bash .omo/notes/prefill-cand-ab.sh
```

The script acquires `/tmp/mesh-specialize-gpu0.lock` before creating evidence or
inspecting GPU artifacts, rejects an existing evidence directory, clears inherited
specialization selectors, sets canonical target off and MTP4, and compares only
TMA off/bulk. It uses the existing `head-bundle-a5e57a21db` by default (override
`BUNDLE` to a source-bound replacement), raw timing, 2048-row chunks, capacity
40960, two output tokens, one measured repetition per fresh process. It takes
seven alternating AB/BA pairs for each of BF16/FP8 and 8192/2048 tokens: 56
processes total, plus each benchmark's internal warmup. The 2048 prompt is the
exact prefix of the 8192-ID input. Required argument order is preserved and
capacity is last. Reports, logs, selector environments, input/binary/PTX hashes,
prefill/draft-prefill seconds, first two generated IDs, and per-pair ID equality
are retained. Invalid or mismatching reports fail closed.

Only note/script files changed. Gate receipts are in
`.omo/notes/prefill-cand-gates.log`. Rust fmt/tests/Clippy/PTX gates are not
applicable because no Rust or kernel implementation changed; no Cargo ran,
no GPU lock was acquired, and no CUDA command ran. `kb: none`: this scoped
note references existing durable knowledge without changing it.
