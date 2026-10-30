# Fused prefill residual-add + RMSNorm + activation quantize, 2026-10-30

Opt-in `MESH_SPECIALIZE_PREFILL_FUSED_QUANT=off|on` (unset = off; other values fail
startup; cached with OnceLock). Class: **EXACT** by construction: the codes, row/group
scales, effective scales, residual sum and any kept BF16 plane match the separate
v2 norm + quantize launches bit for bit. Base revision
`f001625a15851426fe10176d58c9947f4cede576`. GPU operator check and model timing NOT RUN.

## Why

`prefill-kernel-attribution-20261029.md` (pg19-8k, 8192 rows, RTX 5090) puts our prefill
quantize at 8.27 ms FP8 (`fp8_quantize_bf16_rows` x640) and 10.67 ms NVFP4
(`nvfp4_quantize_ninfer` x448), +3.72 and +3.05 ms over NInfer; norms add +3.70 ms. NInfer
also launches a norm and a separate quantizer per edge
(`fp8_a8_quantize_kernel`, `nvfp4_a4_quantize_kernel`), so removing the separate pass is
beyond parity (kernel-research item 7). Each fused edge saves one launch plus one
2048 x 5120 BF16 global write and re-read.

## Edges

| Edge | Before | Fused | BF16 plane |
| --- | --- | --- | --- |
| GDN input norm -> FP8 QKV/Z | `embedding_norm_bf16_prefill` + `fp8_quantize_bf16_rows` | one launch | kept: A/B projections and NInfer gating read it |
| Attention input norm -> FP8 Q/K/V | same | one launch, codes shared by Q/K/V | omitted only when Q, K and V are all FP8 |
| Post-block residual norm -> fused FP8/NVFP4 SwiGLU prefill | `residual_norm_bf16_prefill` + quantizer | one launch; SwiGLU skips its quantize | `post.x` omitted |

MLP activation -> down quantize is not a norm edge and is unchanged. Admission
(`fused_quant_admits`): flag on, explicit prefill, not canonical, rows 9..=2048, width
5120, v2 norm schedule, prefill norm arithmetic exact (rsqrt refused), prefill FP8
quantizer exact (reciprocal refused), `MESH_SPECIALIZE_FUSED_NORM_FP8` off, and
four-byte BF16 / two- or eight-byte code alignment. The MLP edge additionally mirrors
`fp8_swiglu_prefill` / `nvfp4_swiglu_prefill` admission (gate/up geometry, identical
NVFP4 input scale and factor). Anything else takes the unchanged separate path. If a
fused MLP edge ever ran without its SwiGLU consumer, the separate MLP path returns an
error instead of reading the unwritten `post.x`.

## Bit-identity argument

- Norm: the `norm_prefill.rs` 256-thread body (two virtual v2 lanes, v2 slot order,
  `block_sum_halves`, `inverse_rms_rn`, `normalize_pair`), reused, not re-derived. The
  residual add is the same per-element `add.rn` + BF16 RNE. The embedding gather reads
  through the row-ID table, as the separate entry does.
- FP8: each thread owns pairs `thread + 256k` (k = 0..9), the exact ownership of
  `fp8_quantize_bf16_rows` at width 5120, so the per-thread maximum, the full-mask
  butterfly, the 8 warp-maximum shared reduction, `div.rn(max, 448)`, the zero-row scale
  1.0, and the per-value `div.rn` + `cvt.rn.satfinite.e4m3x2` are the same operations
  on the same values. Max is order-independent for finite nonnegative values anyway.
- NVFP4: the rounded row is staged in CTA shared memory and each of the 320 groups calls
  `nvfp4_quantize_ninfer::quantize_group`, extracted unchanged from the standalone entry,
  which now calls it too.
- Arena: the quantized slots live from the norm op through the last consumer
  (`gdn.z.values`, `attn.v.values`, `mlp*.act.values`). Host tests place 9/16/512/2048-row
  plans, baseline and reuse-input, and assert the codes/scales/effective never overlap the
  norm input, projection outputs, `post.sum` or the SwiGLU activation.

## Evidence (CPU only)

Carrack, nightly-2026-09-25, CUDA 13.4 ptxas, source = HEAD archive + patch at
`RT/helper-fquant`, gates in `RT/helper-fquant-gates/status.txt`:
`cargo fmt --all --check` 0; `cargo test -p mesh-specialize --lib` 1834 passed, 0 failed,
1 ignored; clippy `-D warnings` on mesh-specialize and xtask 0; release xtask 0; PTX 0;
`parity-ptx` export 0; `ptxas -arch=sm_120a -v`: `prefill_fused_quant` 56 registers,
0 bytes stack, 0 spill stores/loads, 11264 bytes static shared, 1 barrier.

## Operator check (written, NOT RUN)

`xtask specialize prefill-fused-quant-check` runs 64 cases: rows 1, 2047, 2048, 2049 x
{embedding gather with reversed IDs, residual add} x {BF16 kept, omitted} x {FP8, NVFP4
global scale 0.5, 1, 16}. Reference is the existing separate entries
(`residual_norm_bf16_prefill`/`embedding_norm_bf16_prefill`, then
`fp8_quantize_bf16_rows` or `nvfp4_quantize_ninfer` chunked at its 2048-row limit). It
compares residual, normalized, codes, scales and effective bytes with poisoned guards,
and requires an omitted plane to stay untouched. Inputs include a zero row and a
signed-zero group. Rows 1 and 2049 lie outside runtime admission; they check the kernel
contract only.

Parent command (GPU0, takes `/tmp/mesh-specialize-gpu0.lock`):
`EVIDENCE_ROOT=/data/parity4-evidence-20261025/<fresh> bash .omo/notes/fquant-run.sh`.
It runs the operator check and 7 alternating off/on pairs at pg19-8k 8192 and its first
2048 raw IDs, BF16 and FP8 KV, 2 output tokens, recording `prefill_seconds` and
requiring identical generated IDs and actual FP8, NVFP4 and kept-BF16 selections.

## Limitations

- No GPU execution: exactness, launch safety and speed are unverified on device.
- Decode, verify, canonical and MTP draft paths are untouched by construction.
- `MESH_SPECIALIZE_FUSED_NORM_FP8=on` disables this candidate, it does not compose.
