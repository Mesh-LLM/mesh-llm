# Prefill residual/embedding norm, 2026-10-24

Opt-in `MESH_SPECIALIZE_PREFILL_RESIDUAL_NORM=off|on` (unset = off; other values fail
startup; cached with OnceLock). Class: **EXACT** (bit-identical to `residual_norm_bf16_v2`
and `embedding_norm_bf16_v2`). GPU NOT RUN.

## Measured gap (2026-10-24, FP8 KV, 32K prompt, 16 chunks x 2048 rows, RTX 5090)

| Ours | ms | launches | NInfer | ms | launches |
| --- | --- | --- | --- | --- | --- |
| `residual_norm_bf16_v2` | 31.2 | 1024 | `rmsnorm_cta_bf16x2_kernel` | 21.4 | 2144 |
| `embedding_norm_bf16_v2` | 20.0 | 1041 | `rmsnorm_warp_bf16x2_kernel` | 5.6 | 544 |
| total | 51.2 | | total | 27.0 | |

## NInfer source (read-only reference, newest dev head 2c94555b8)

- `ninfer-src/src/ops/normalization/rmsnorm/dispatch.cpp:20`: plain/offset epilogue at D=5120 picks `Instance::D5120`.
- `ninfer-src/src/ops/normalization/rmsnorm/launch.cu:65-71`: D5120 = `rmsnorm_cta_bf16x2_kernel<Kind, 256, 10, true, 5120>`, grid = rows,
  256 threads, 10 bf16x2 words per thread, weight prefetched, width a compile-time constant.
- `ninfer-src/src/ops/normalization/rmsnorm/kernel/cta.cuh:11-76`: one CTA owns one row; x and weight loaded in the same pass
  (`:36-41`), per-thread sum of squares, `block_reduce_sum` over 8 warps (`:47-49`), single write
  pass (`:54-75`).
- `ninfer-src/src/ops/normalization/rmsnorm/launch.cu:89-93` and `kernel/warp.cuh:12-73`: `rmsnorm_warp_bf16x2_kernel` is the D<=256
  one-warp-per-row route (head norms); not a hidden-row case.
- NInfer does **not** fuse the residual add into the norm kernel. The add is the epilogue of the
  preceding GEMM (`ops/linear/common/epilogue.cuh:13` `LinearResidualAddEpilogue`), and the
  norm then reads the already summed row. We already have that split under the FP8 linear-add
  path (`post_norm` through `embedding_norm`); the `residual_norm` launch below is the
  non-fused fallback path.

## Where our time goes

`norm_v2.rs` runs 512 threads per row with six bf16x2 slots, of which width 5120 uses five
(2560 pairs / 512). 512-thread CTAs are 16 warps with a 16-slot cross-warp serial add,
and 5 of 6 slots live; NInfer D5120 runs half the threads with two live-words-per-slot pairs
(ten words) at 256 threads, so a 2048-row chunk fits twice the CTAs per SM and each
reduction has half the warps. The entry norm also wrote a residual copy that is dead for
the 18 GDN/attention input norms and the 64 post norms.

## Design (EXACT)

Two new Rust NVPTX entries in `kernels/nvptx/norm_prefill.rs`, ABI-identical to the v2 pair:

| Kernel | Grid x block | Notes |
| --- | --- | --- |
| `residual_norm_bf16_prefill` | rows x 256 | width 5120 only; 10 bf16x2 words per thread |
| `embedding_norm_bf16_prefill` | rows x 256 | width 5120 only; null `residual` skips the copy |

Bit-identity argument. A 256-thread CTA runs two *virtual* v2 threads, `t` and `t + 256`,
each with the v2 five-slot order (slot ascending, low element before high). Virtual warps
`w` (lower half) and `w + 8` (upper half) are reduced with the same v2 butterfly
(`warp_butterfly_sum`, reused from `norm_v2.rs`). The sixteen warp totals are stored in
virtual-warp order and every thread adds them in ascending order exactly like `block_sum` in v2.
Hence every partial, every warp total and the block total match v2 bit for bit, as do the
shared `inverse_rms_rn` factor and the epilogue (`normalize_pair`, reused). Pair ownership
and the v2 owner mapping are unit-tested on the host (`prefill_residual_norm.rs`).

Residual copy elision (embedding kernel only, null pointer). Skipped when no later launch
reads it: the GDN/attention input norms and `fp8_a16::post_norm` (`post_sum` aliases `table`
under the identity row ids, so the rewrite is a no-op). The entry norm and its `hidden` copy
stay (`embedding_norm_entry` sets `keep_copy`). Exact: the elided write is a dead store.

## Host wiring (prefill only)

Admission is `Enqueue::prefill` (set only for `Head::Prefill` and `Head::Discarded`), width 5120
and the existing `norm_kernel` v2 admission (4-byte alignment). Decode, verify, graph capture
and `Head::Last` forwards never see these kernels. `forward_prompt_chunk` routes explicit
prompt chunks through `Head::Prefill` when only this flag is on; with the small-kernel flag on it
is exactly `forward_prefill`. Flag off: no kernel resolved, no launch, argument or ordering
changes.

## Operator check

`xtask specialize prefill-residual-norm-check --ptx PATH --device 0 --output NEW_FILE`.
Rows 1, 7, 2048 at width 5120, random BF16 inputs, 0xa5 poisoned 64-byte guards after every
output, reference = the existing v2 kernels at 512 threads. Compares `sum`, `normalized`,
`residual`, a null-residual run (normalized only) and the identity-alias run. Reports max abs
diff, bit-mismatch counts, finite flag, guard flag, and per-kernel registers, shared and
local bytes. Pass = zero bit mismatches.

## Expected effect (not measured)

Reaching NInfer's ~27 ms from 51.2 ms is the ceiling for this lane; expect 10-20 ms of the
24 ms gap: the CTA geometry now matches NInfer, but we still use our own rounded
`div/sqrt` epilogue (the price of EXACT) which NInfer replaces with `rsqrtf`. The remaining
few ms need a CHANGED `rsqrt` epilogue, deliberately not done here.

## Limits

GPU NOT RUN: PTX built offline only; registers, local bytes and timing unknown. Width 5120 only;
other widths, odd pointers and the MTP/draft paths keep v2. Not qualified for default.
