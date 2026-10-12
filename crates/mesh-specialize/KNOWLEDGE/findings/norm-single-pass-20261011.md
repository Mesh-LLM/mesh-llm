# Single-pass RMSNorm kernels (`MESH_SPECIALIZE_NORM_KERNEL=v2`)

Status: Opt-in (`MESH_SPECIALIZE_NORM_KERNEL=v2`), measured; changes tokens, quality score queued (score-w15-20261011). Commit 1831e0357.
Evidence: KNOWLEDGE/evidence/norm-v2-20261011/

## Why

The gap budget puts our norms at about 3x NInfer. NInfer `rmsnorm_cta_bf16x2_kernel`
(512 threads/CTA, one CTA per row, all rows in one launch) takes 4.1 us per launch for
T=1..128. Ours: `residual_norm_bf16` ~15.6 us at 5 rows and ~22 us at 512 rows;
`embedding_norm_bf16` ~17 us at 512 rows.

Legacy `residual_norm_bf16` (256 threads) does scalar u16 loads. Pass 1 writes the BF16
sum to global memory and accumulates squares. An 8-step shared tree follows, with a
barrier per step. Pass 2 rereads the sum from global memory along with the weight, then
writes both the BF16 output and an FP32 `unrounded` buffer. Legacy `embedding_norm_bf16`
works the same way: it rereads the table and weight in pass 2 and writes FP32
`unrounded`.

## Design

`kernels/nvptx/norm_v2.rs` adds `residual_norm_bf16_v2` and `embedding_norm_bf16_v2`.
Each takes the same parameter list as its legacy kernel, so host argument packing is
unchanged.

- Launch: one CTA per row, `grid = [rows]`, `block = [512]`. All rows go in one launch.
- Loads: bf16x2 words (`u32`). Each thread owns pairs `thread + 512 * k` for k in 0..6,
  which admits even widths up to 6144. Qwen 27B hidden 5120 uses exactly 5 pairs on
  every thread. All loads, weight included, are issued before the first FP operation and
  stay in registers. Nothing is reread from global memory.
- Reduction: a full-mask `shfl.sync.bfly` butterfly within each warp (5 steps, `add.rn`).
  Lane 0 of each warp writes its total to a 16-slot shared array, then one `bar.sync`.
  Every thread then adds the 16 warp totals in ascending warp order, so all threads hold
  the same bits and no second barrier is needed.
- Writes: residual_norm writes the BF16 `sum` (callers need it as the next residual) and
  `normalized`. embedding_norm writes the residual copy and `normalized`. Neither writes
  the FP32 `unrounded`, and the pointer is ignored.
- Width 128-bit loads were rejected. Arena slots are 256-byte aligned, but the head path
  passes `row_ids + 4 * row` and the entry path may pass the raw embedding table. The
  table row stride (5120 * 2 bytes) is 16-byte aligned, but we only need 4-byte
  alignment to be safe everywhere, and bf16x2 is NInfer's own granularity.
- 512 threads rather than 256: 5120 / 2 / 512 = 5 pairs per thread with no tail. At 256
  threads it would be 10 pairs per thread and 3x the register arrays, which is a lower
  occupancy risk for nothing gained at the 1..8-row decode shapes.

Host (`src/kernels/cuda/stream_forward/norm_kernel.rs`): `MESH_SPECIALIZE_NORM_KERNEL`
accepts `legacy` (the default, also used when unset) or `v2`. Any other value is rejected
at executor construction. It is parsed once into a `OnceLock`, the same pattern as
`decode_norm.rs`. Unit tests cover the default, junk rejection and admission.
`Functions::embedding_norm_launch` / `residual_norm_launch` return `(kernel, threads)`.
`v2` is used when `width` is even, between 2 and 6144, and every BF16 pointer is 4-byte
aligned. Otherwise the launch falls back to the legacy path. `ops.rs` routes every
`embedding_norm` and `residual_norm` launch through these functions for every row count:

| Site | Kernel under v2 |
| --- | --- |
| `layers.rs` entry norm (`first_norm`) | `embedding_norm_bf16_v2` |
| `layers.rs` GDN input norm (ninfer path, `e.embedding_norm`) | `embedding_norm_bf16_v2` |
| `layers.rs` ~L262 / ~L474 GDN and attention post `residual_norm` | `residual_norm_bf16_v2` |
| `fp8_a16.rs::post_norm` (after fused linear-add, identity alias) | `embedding_norm_bf16_v2` |
| `layers.rs` head norm (`head_rows` batched and `head_row`) | `embedding_norm_bf16_v2` |
| `fused_norm_fp8.rs` fallback that calls `embedding_norm` | `embedding_norm_bf16_v2` |

The fused `embedding_norm_fp8_bf16` launch (`MESH_SPECIALIZE_FUSED_NORM_FP8=on`) is a
different kernel and is unchanged.

Decode-wide interaction: when `v2` admits a launch, it replaces `embedding_norm_bf16_wide`
as well. Both kernels are register-resident, and v2 also removes the shared tree. When
`v2` does not admit a launch, `embedding_norm_for` still applies the
`MESH_SPECIALIZE_DECODE_NORM` decision unchanged. With `legacy`, nothing changes.

The report JSON gets `report["norm_kernel"]`, added after the literal in
`stream_forward.rs::report()`, with keys schedule/env/kernels/threads/scope/arithmetic.

Attribution: `norm_v2.rs` carries the SPDX Apache-2.0 header and a modification notice
in the format of `gated_rms_norm_ninfer.rs` (NInfer e31bc99b, `src/ops/kernel/rmsnorm.cuh`,
`rmsnorm_cta_bf16x2_kernel`, structure only).

## Unrounded-reader audit

I grepped `unrounded`, `.raw`, `post_raw`, `entry.raw`, `*.norm.raw`, `NormSlots` and
`plan.get(...)` across `src/`.

- Stream forward (the path this switch changes): the FP32 norm outputs land in arena
  slots `entry.raw`, `gdn.norm.raw`, `attn.norm.raw`, `head.norm.raw`, `gdn.post.raw`
  and `attn.post.raw`. These slots are only ever passed as kernel output pointers
  (`layers.rs:48`, `:258/:264`, `:471/:476`; `fp8_a16.rs:126-135`;
  `fused_norm_fp8.rs:92`). No kernel reads them as input, `program.rs` lists no op that
  consumes them, and no readback reads them (`verify_logits.rs` downloads logits only).
  They have no readers.
- Readers outside stream forward, all audit or qualification paths, none of them changed:
  `cuda/residual_norm.rs` (unit comparison against `reference/residual_norm.rs`),
  `cuda/embedding_norm.rs` (wide-vs-legacy digest), `residency_entry.rs`,
  `native_parameter_trial.rs`, `attention.rs`, `projections.rs`. These launch
  `embedding_norm_bf16` / `residual_norm_bf16` by name and keep the legacy kernels.
- Resident (non-stream) paths `resident_norm/norm.rs` and `resident_embedding.rs`
  allocate `unrounded` and drop it without reading it. They are not routed by this
  switch and keep legacy.

Conclusion: no non-audit reader exists, so v2 does not write `unrounded`. The audit
paths keep the legacy kernels.

## Expected bit-identity

- `residual_norm_bf16_v2.sum`: bit-identical. Each element is computed the same way,
  `bf16_rne(add.rn(residual, branch))`.
- `embedding_norm_bf16_v2.residual`: bit-identical (a copy of the source bits).
- `normalized`: **not guaranteed bit-identical.** Each per-element operation matches
  legacy: `mul.rn` square, `add.rn` accumulate, `div.rn` mean, `add.rn` epsilon,
  `sqrt.rn`, `div.rn` reciprocal, `mul.rn` by factor, `add.rn` 1+w, `mul.rn`, BF16 RNE.
  The FP32 sum of squares, however, is accumulated in a different order. Legacy uses 256
  per-thread strided partials, then a shared tree with strides 128/64/32 and a shuffle
  tail (embedding) or a 128..1 tree (residual). v2 uses 512 per-thread partials over pair
  slots, low before high, then a butterfly and an ascending 16-warp sum. A one-ulp change
  in the factor can flip BF16 rounding on some elements. The switch therefore changes
  arithmetic and stays default `legacy` until a quality gate passes.
- v2 against `embedding_norm_bf16_wide`: same conclusion. Wide matches legacy exactly; v2
  does not.

## Compile risks

- `norm_v2.rs` imports `pub(super)` helpers from `embedding_norm.rs` (`thread_and_row`,
  `store_partial`, `load_partial`, `reduction_barrier`, `fp32_add_rn`, `fp32_multiply_rn`,
  `inverse_rms_rn`, `decode_bf16`, `encode_bf16_rne`), the way `embedding_norm_wide.rs`
  does. The `store_partial`/`load_partial` SAFETY comments refer to a 256-slot array. v2
  uses slots 0..16 of its own 64-byte array, so the index range is a subset.
- Register pressure: residual v2 keeps 4 x 6 u32 arrays live (residual, branch, weight,
  sum). The first two die after pass 1, so peak live is about 24 + scalars. That should
  fit within 64 registers at 512 threads (the 64-register cap from `maxrregcount` would
  allow 2 CTAs/SM). Check the ptxas report for spills.
- `usize::is_multiple_of` / `u64::is_multiple_of` are already used in this crate
  (`verify_schedule.rs`, `head_schedule.rs`).
- `functions.rs` stores `Option<norm_kernel::Kernels<Function>>`, a new private
  generic struct with `pub(super)` fields.

## Test plan (Carrack)

1. Build: confirm `residual_norm_bf16_v2` / `embedding_norm_bf16_v2` appear in the PTX,
   with ptxas reporting registers and no spills. `cargo test` for `norm_kernel` unit tests.
2. Kernel trial: extend `cuda/residual_norm.rs` / `cuda/embedding_norm.rs` to launch v2
   (512 threads) against the same fixtures. Assert `sum`/residual copy bit-identical to
   legacy and `normalized` within 1 BF16 ulp of `reference/{residual,embedding}_norm.rs`.
   Report the count of differing elements. Cover widths 5120, 6144, 2 and 4 (tail lanes),
   rows 1, 5 and 512, and the `table == residual` identity alias.
3. Sanitizers: memcheck, racecheck and synccheck on a decode and a prefill forward with
   `MESH_SPECIALIZE_NORM_KERNEL=v2`. Expect zero errors and hazards.
4. Throughput A/B, legacy vs v2, 3 runs each: decode tok/s (story-128, pg19-512), MTP4
   tok/s with acceptance, prefill tok/s at 512 and 2048 rows. Use the kernel profile to
   confirm per-launch time for the norm kernels (target near 4 us).
5. Determinism and correctness: md5 of the generated tokens, repeated v2 runs identical.
   Expect a mismatch against legacy (normalized differs).
6. Quality gate: verify-mode and decode-mode quality scores against the current default
   thresholds. Flip the default only after both pass.

## Measured (w14, 2026-10-11, RTX 5090, single run each)

| Cell | legacy | v2 | Tokens |
| --- | --- | --- | --- |
| Prefill pg19-512 | 10,432 | 10,668 (+2.3%) | differ (fc866aa3 -> e5ae2afa) |
| Prefill story-128 | 3,612 | 3,785 (+4.8%) | differ (a67406c0 -> 83ec6843) |
| Decode pg19-512 / story-128 | 65.57 / 65.76 | 66.52 / 66.68 (+1.4%) | — |
| MTP4 pool pg19-512 / story-128 | 160.45 / 113.43 | 158.30 / 124.31 | acceptance 0.597->0.556, 0.349->0.378 |
| Chunked wiki-2k / pg19-8k | 11,652 / 10,380 | 11,943 / 10,594 (+2.5% / +2.1%) | wiki identical, pg19-8k differs |

v2 changes summation order, so it stays opt-in until decode, verify and FP8 quality rows pass against NInfer.
