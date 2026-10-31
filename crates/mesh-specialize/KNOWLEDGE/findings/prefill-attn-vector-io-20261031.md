# Prefill attention vector I/O candidate, 2026-10-31

Selector `MESH_SPECIALIZE_PREFILL_ATTN_VECTOR_IO=off|on`, unset = auto (see "Measured and default" below), read once. `on`
requires `MESH_SPECIALIZE_KV_FP8_PROMPT_MMA_V3` (the default FP8 prompt path) and swaps only
the producer to `attention_prompt_fp8_mma_v3_k_rotated_vio`; merge, grid, block, 99,072-byte
shared arena and split policy stay v3. Class EXACT vs v3: same values, rounding and order.

Motivation (CPU analysis, `.omo/notes/prefill-attn.md`): the 8K FP8 producer gap (66.41 vs
58.62 ms) fits a per-CTA fixed excess of +6.49 us SM-time and only +0.205 us per visited key
tile. Against NInfer 2c94555b the key loops match in SASS. The per-CTA differences:
Q staging uses eight scalar BF16 loads per lane at an 8-element stride
(`kernels/nvptx/attention_prompt_fp8_mma_ops.rs:126-133`; NInfer
`causal/mxfp8_tiled_mma.cuh:95-99` loads `lane + 32r`, warp-coalesced), and partials are
stored as scalar FP32 (`attention_prompt_fp8_mma.rs:131-139`; NInfer `float2`,
`causal/epilogue.cuh:8-10`). The candidate loads each lane's eight contiguous BF16 with one
16-byte vector load and stores partial pairs with 8-byte vector stores. The Q-quantize IEEE
division (`attention_prompt_fp8_mma_ops.rs:144-145`, NInfer uses a reciprocal) is
deliberately unchanged, because changing it would make the candidate CHANGED.

Operator check: `xtask specialize prefill-attn-vector-io-check` requires byte-identical work,
output and raw planes against v3 for splits 1/selected/8, rows 9/64/513/2048 and past
0/2047/8191/30719, plus the existing FP64 oracle limits and zero local bytes.
GPU NOT RUN by the helper; parent scripts: `.omo/notes/prefill-attn-{ncu,run,san}.sh`.

## Measured and default (2026-10-31)

FP8 KV, MTP4, pg19-8k, 256 outputs, 7 alternating off/on pairs (parent run on bundle
`helper-pattn-gates`): prefill ratio on/off median 0.9940, range 0.9919-0.9958, about
597.0 to 593.4 ms. Rounds and IDs were identical in every pair (EXACT). The BF16 `on` arms
failed with the strict "requires MESH_SPECIALIZE_KV_FP8_PROMPT_MMA_V3=on" error, as designed.
FP8 32K and the sanitizer rows were still pending at the time of writing.

The selector is now tri-state, following `MESH_SPECIALIZE_DEVICE_PROPOSAL`. Unset means `auto`:
the vio producer runs exactly where an explicit `on` would be valid, which is the resolved
FP8 prompt MMA v3 path. Everywhere else, including BF16 KV, auto quietly keeps the existing
entry. An explicit `on` is strict; `off` is the v3 control. The report carries
`kv_fp8_prompt_mma.vector_io_selected` (`auto|on|off`) and `vector_io_applied` (bool).
