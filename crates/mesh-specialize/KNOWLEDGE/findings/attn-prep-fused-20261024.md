# Fused prefill attention preparation, 2026-10-24

Opt-in `MESH_SPECIALIZE_ATTN_PREP_FUSED=on`; unset or `off` leaves every launch, argument and
ordering unchanged. Other values fail startup (OnceLock). Class: **EXACT** by construction (identical
arithmetic and rounding points, unchanged codec); not yet confirmed on a GPU. **GPU NOT RUN.**

## NInfer ordering (ninfer-src, 2c94555b8)

`src/models/qwen3_5/execution/text.cpp`: input rmsnorm :153, projections :158, Q norm :168, K norm :169,
`text_rope` :170, attention :175, `sigmoid_mul` :179, `linear_add` :180. Fused norm+RoPE:
`src/ops/rope/rmsnorm/kernel.cuh:50` (`rmsnorm_rope_d128_kernel`, one warp per head, eight heads per CTA).
KV write: `src/ops/kv_cache/kernels/write/fp8.cuh:63` (`write_fp8_kernel`, warp per (token, head), K and V
quantized from the prepared inputs, no BF16 scratch). Gate: `src/ops/elementwise/sigmoid_mul.cu:37`
(BF16x8 packs).

## Our chain replaced (prompt-direct FP8 prefill, rows >= 9)

| Old launches per attention layer | New |
| --- | --- |
| `attention_qk_prepare_*` (Q) + (K) | `attention_prep_qk_fused`: ceil(rows*(qh+kvh)/8) x 256 |
| `attention_kv_append` + `kv_fp8_encode_*` (K, V) | [`kv_fp8_encode_*_hadamard` for rotated K] + `attention_prep_kv_encode`: (1|2)*rows*kvh x 256 |
| `attention_gate_bf16[_rows]` | `attention_gate_fused`: ceil(count/2048) x 256 |

Dropped work: Q/K normalized and unrounded-FP32 diagnostic planes, the BF16 scratch append (the prompt-direct
path never decodes it back, see `prompt_attention.rs` and `kv_fp8_store(prompt_direct)`), and the gate's
sigmoid/product diagnostics. None has a stream-forward reader; the check compares only live outputs.
The encoder is the unchanged `kv_fp8::encode_row` and rotated K uses the unchanged Hadamard kernel,
so codes, scales and status are bit-identical. The K/V encode is not merged with the Q/K kernel: the
encode needs a CTA-wide reduction over one 256-channel row, a different shape from the warp-per-head norm.
Without prompt-direct FP8 (BF16 cache, rows 1..8 direct path, decode, graph) only the Q/K and gate fusions
apply, or nothing if not prefill.

## Interaction with r1-gate (`MESH_SPECIALIZE_PREFILL_SMALL_KERNELS`)

Independent flag and `Functions::attn_prep` handle. With both on, this lane wins for the ops it fuses
(Q/K prepare, gate when count % 8 == 0); the small flag still serves everything else. Prompt forwards route
through `forward_attn_prefill`, which delegates to `forward_prefill` when this flag is off.

## Operator check

`xtask specialize attn-prep-fused-check --ptx PATH --device 0 --output NEW_FILE`: rows 1/7/2048; Q+K
layouts (24/4 heads x 256, 3/2 x 128, partial final warp group); K/V encode at past 0 and 30719, with and
without rotated K; gate. Reference is the old kernel chain on identical inputs; poisoned 64-byte guards,
finite outputs, max abs diff, bit mismatches, CUDA register/shared/local per fused kernel. Host tests cover
flag parsing and the CTA index maps.

## Expected effect (32K FP8 prefill, 16 chunks)

Old about 66 ms (prepare 27.5 + 4.4, gate 25.6, encode 6.4, append 2.4). NInfer equivalents: rope 1.4, sigmoid_mul
4.9, write 1.3 plus norm share. Expect roughly 25-40 ms saved: the 27.5 ms is one CTA per head with 256 threads
(grid 49152) and the 25.6 ms gate drops FP32 diagnostic traffic (4 of 5 planes). Unmeasured.

## Limits

Gate fusion needs count % 8 == 0 and 16-byte aligned arena slots (256 B aligned). Graph/position variants
unchanged. Rotated-K path still has a separate Hadamard launch. Local-memory bytes must be confirmed on the GPU
(PTX has no `.local` in the three entries).
