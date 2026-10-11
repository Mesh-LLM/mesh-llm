# Decode RMSNorm widening and gated RMSNorm decode switch (candidate, unmeasured)

Status: Default (wide norm). DECODE_NORM=wide decode 63.86/63.83 vs legacy 62.93/63.06 tok/s (+1.5%), rep0 md5 44ce928a/e3266aa9 unchanged. GATED_RMSNORM=on stays opt-in: 65.60/65.59 vs 65.12/65.11 (+0.7%) but tokens change (7cdd3c53/42aff7f9); quality gate not run.

Evidence: KNOWLEDGE/evidence/wave-defaults-20261011/ (Carrack RTX 5090, OUT=256 decode/MTP4, 2 reps prefill/chunked, commit 5bb1bad95).

## Where the 82 launches come from

Each launch below is `embedding_norm_bf16` at one row, so one 256-thread CTA on one SM.
Counted by reading `stream_forward/layers.rs`, `fp8_a16.rs` and `ops.rs` with the
default schedules (GDN fusion `ninfer`, FP8 residual `fused`) for Qwen3.8-27B with
64 layers (48 GDN, 16 attention):

| Site | Code path | Per token |
| --- | --- | ---: |
| Entry norm | `layers::entry` -> `embedding_norm` | 1 |
| GDN input norm | absorbed by `gdn_norm_gating_ninfer` when admitted | 0 |
| Attention input norm | `norm_projection_input` -> `embedding_norm` | 16 |
| Post-block norm, all layers | `fp8_linear_add` then `post_norm` -> `embedding_norm` | 64 |
| Final norm | `head_row` -> `embedding_norm` | 1 |
| Total | | 82 |

`residual_norm_bf16` is not launched under the default fused residual schedule. The
MLP down projection's add goes straight into `hidden` with no norm. The GDN gated norm
(`gdn_gated_rms_norm`, 48 CTAs per launch, 48 launches per token) is a separate
family and is covered by the switch below.

## Change 1: `MESH_SPECIALIZE_DECODE_NORM=wide|legacy` (default `wide`)

`embedding_norm_bf16_wide` (`kernels/nvptx/embedding_norm_wide.rs`) has the same ABI,
grid (`[rows]`) and block (256) as `embedding_norm_bf16`. `Functions::embedding_norm_for`
picks it for 1..=8 rows and widths up to 6144. Prefill keeps the legacy kernel.

What it changes: the legacy column loop stores `residual[c]` before it loads the next
`table[c + 256]`. Because `table` may alias `residual`, the compiler cannot hoist the
loads, so the 20 loads per thread (width 5120) run one after another. The second pass
then reads the table and the weight again. The wide kernel loads all of a thread's
table and weight elements into registers first (40 independent loads), then writes the
residual, reduces, and computes the outputs from registers.

Why it is bit-identical by construction:

- Same column-to-thread map (`thread + 256 * k`).
- Same per-thread accumulation order (ascending `k`), using `add.rn(partial, mul.rn(x, x))`,
  the same operations as `fp32_sum_square_rn`.
- Same reduction: shared strides 128, 64, 32, then the warp-0 `shfl.sync.down` tail
  (shared `warp_reduce_sum`), then `TOTAL_SLOT`.
- Same `inverse_rms_rn` and the same output arithmetic and `encode_bf16_rne`, all
  imported from `embedding_norm.rs`.
- The alias stays safe: each thread reads all of its own elements before it writes
  any, writes back the same bits, and touches no other thread's columns.

Default is `wide` because of the argument above. If the parent's checks fail (decode
md5 not e3266aa9 / 44ce928a, or the entry trial's `wide_bit_identical` is false), flip
the default in `decode_norm.rs::parse` to `legacy`.

Launch count stays at 82. This change shortens each launch; it does not remove any.

Risk to check before trusting it: if LLVM does not fully unroll the 24-slot loops, the
two `[u16; 24]` arrays go to local memory. Look for `local_bytes == 0` in the entry
trial's `wide_resources`. If it is nonzero, the kernel is still correct but probably
slower, and the default should go to `legacy` until that is fixed.

## Change 2: `MESH_SPECIALIZE_GATED_RMSNORM=on` (default `off`)

With the switch on, `gated_norm_prefill` admits 1..=8 rows as well, and the GDN gated
norm runs as `gdn_gated_rms_norm_ninfer`: `ceil(48 / 4) = 12` CTAs of 128 threads at
decode, instead of 48 CTAs of 256 for `gdn_gated_rms_norm`. Launch count is unchanged
(48 per token). This changes arithmetic: one BF16 rounding, FP32 SiLU with
`ex2.approx`, and `rsqrt.approx`. Decode tokens are expected to differ from e3266aa9 /
44ce928a. Verify forwards (2..=8 rows) switch with decode, so MTP accepted output
should still equal ordinary greedy decode under the same setting. That needs checking.

Before any default change it needs the full gate in [quality-gates](quality-gates.md):
decode-mode scoring (`MESH_SPECIALIZE_SCORE_MODE=decode`, `--decode-only`), with the
run report showing `gdn_gated_norm_prefill.decode_gated_rmsnorm == true`, plus the
generation check and the MTP equality row. The prefill decode-mode PASS from
2026-10-06 covered only rows >= 9.

## Not done

- Fusing the post-block norm into the FP8/NVFP4 linear+add epilogue. That needs a
  grid-wide reduction over all 5120 outputs after the GEMV. Making it bit-identical
  would mean replaying the 256-partial tree in the GEMV's last CTA, and those kernels
  belong to another agent. This is the only route that removes the 64 post-norm
  launches.
- Multi-CTA or cluster norms: one row is 10 KB, so splitting it across CTAs adds a
  cluster barrier and a DSMEM exchange to a launch that is already latency-bound.
  Any version that changes the reduction tree would also change the bits.
- Fused RMSNorm + FP8 quantize: already measured at -0.4% for prefill (see the gap
  summary). Not repeated.

## Parent checks

1. Build the NVPTX module and host crate; run the entry trial (`embedding_norm::run`)
   and confirm `all_passed`, `wide_bit_identical` on every case, and `wide_resources`
   with zero local bytes.
2. Plain decode, default env: story-128 md5 `e3266aa9`, pg19-512 md5 `44ce928a`.
   Repeat with `MESH_SPECIALIZE_DECODE_NORM=legacy` as the control.
3. Decode tok/s, `wide` vs `legacy`, same session. The upper bound is about 1 ms per
   token (82 launches at ~12 us each).
4. MTP4 with the default env: `verify_argmax_chain_equal` true.
5. `MESH_SPECIALIZE_GATED_RMSNORM=on`: decode-mode quality gate, generation check, MTP
   equality, then tok/s.

kb: this file.
