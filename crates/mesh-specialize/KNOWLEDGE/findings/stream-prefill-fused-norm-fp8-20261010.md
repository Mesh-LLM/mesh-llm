# Fused RMSNorm and FP8 quantize for prefill (2026-10-10)

`MESH_SPECIALIZE_FUSED_NORM_FP8=on` replaces `embedding_norm_bf16` followed by
`fp8_quantize_bf16` with one `embedding_norm_fp8_bf16` launch before the GDN
QKV and attention Q projections. It applies to forwards of 9 or more rows with
FP8 weights. Without input reuse, the fused codes go into the first
projection's own slots; the other projections in the group quantize their own
inputs, as before. The default is `off`.

## Results

Carrack RTX 5090, 32 output tokens, two repetitions per arm, arms interleaved.
Evidence: [stream-prefill-fused-norm-fp8-20261010](../evidence/stream-prefill-fused-norm-fp8-20261010/).

| Prompt | `off` prefill tok/s | `on` prefill tok/s | Tokens |
| --- | --- | --- | --- |
| pg19-512 | 8,365-8,372 | 8,337-8,339 | identical (`fc866aa3`) |
| story-128 (106 rows) | 3,376-3,379 | 3,365-3,367 | identical (`f85b8435`) |

The fused kernel is token-identical and about 0.4% slower. It runs one block per
row and does two reductions (sum of squares, then absolute maximum) in that
block. The separate quantize kernel costs only 1.66 ms per pg19-512 prefill
after the hardware E4M3 conversion change, so there is little to win, and the
fused kernel's extra reduction offsets it.

The first trial (`p8a/`) never took the fused path because it required the
`reuse-input` quantize schedule, which is incompatible with the default verify
schedule. The wiring now works with the baseline quantize schedule.

Sanitizers were not run because the path stays off.
