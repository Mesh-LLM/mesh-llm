# Rotated FP8 prompt tensor-core attention

Class: CHANGED. Flag: `MESH_SPECIALIZE_KV_FP8_PROMPT_MMA=off|on`, default off.
Carrack qualification pending.

The prompt path now has a 128-query/64-key tile, eight warps, direct cached
E4M3 K operands, unit block-scaled SM120a QK MMA, normalized H256 query rotation,
per-query E4M3 quantization, online softmax, and FP16 tensor-core PV. K is never
decoded to BF16. V codes are staged once per key tile and converted to FP16.
Each CTA writes FP32 unnormalized partials with max/sum; a separate merge
normalizes 1..8 partitions. The wave selector targets Carrack's 170 SMs.

Admission requires FP8 KV, the ninfer tiled prompt profile and
`MESH_SPECIALIZE_KV_FP8_GROUPED=on`; prompt-direct conflicts. The grouped flag
in turn requires direct FP8 split-decode attention and also rejects
prompt-direct, so the admitted set is the intersection of both checks:
`KV_DTYPE=fp8`, `KV_FP8_DIRECT=on`, split-decode attention profile, ninfer
tiled prompt schedule, `KV_FP8_GROUPED=on`, `KV_FP8_PROMPT_DIRECT=off`. Both
checks read the grouped selection through `kv_dtype::grouped::from_env`.

## Integration rule (gap/integ, 2026-10-22)

Exactly one rotated K append runs per layer and it is m3's. With both flags on:

- `kv_fp8_store` encodes the new chunk's K scratch rows once with m3's
  `kv_fp8_encode_bf16_width256_hadamard` (V uses the ordinary encoder), and
  because the prompt chunk is prompt-direct it returns before any scratch
  decode. Decode/verify rows 1..5 append with m3's
  `attention_kv_append_fp8_hadamard[_position]`.
- The prompt dispatcher no longer launches
  `attention_kv_append_fp8_hadamard_prompt`; it only runs the rotated partial
  and merge on the planes m3 already wrote.
- Prompt chunks outside the prompt-direct row range (or any non-direct chunk)
  use m3's inverse-rotating scratch decode before ordinary attention.

m3's encoder and this lane's entry implement the same normalized Sylvester
H256 (natural channel order, `(a+b, a-b)` butterflies, 1/16 scale), the same
E4M3 code layout (one byte per channel) and the same represented FP16 scale
rule; the two differ only in FP32 summation order (last-ulp rounding before
quantization) and in invalid-row status bits, so the prompt reader is unchanged. The lane-local entry stays in the
PTX and is still used by `kv-fp8-prompt-mma-check` for its isolated fixture.
Carrack must confirm the end-to-end session (prompt then decode/verify) with
both flags on, since the operator checks exercise each half separately.

The operator command is `xtask specialize kv-fp8-prompt-mma-check --ptx PATH
--device 0 --output NEW_FILE`. It checks rows 64, 512, 2048 and ragged 513 at
past 0, 2048 and 30719, every head/channel of the first/last two rows,
63/64/127/128/129 when in range, and a sixteen-point stride sweep against independent
host FP64 math on inverse-transformed dequantized rotated K and unrotated V.
Limits are maximum absolute error 0.02 and mean absolute error 0.002. The check
reports per-case maximum/mean error, worst query row, and oracle elapsed time.
The largest case samples 23 rows: about 17.85 billion scalar arithmetic
operations, estimated 119 seconds at 150 million operations/second, plus
softmax and allocation overhead; budget 180 seconds single-thread in release.
This is a cost estimate, not a measured Carrack runtime.
It also checks split 1, selected split and split 8, repeat/null-raw behavior, finite values,
append status and guard bytes. Synthetic CUDA event timings compare partial+merge
against whole-prefix scratch decode plus tiled BF16, informational only. The
control uses ordinary unrotated cache encoding; output equality is not claimed.

Local validation is recorded in the lane handoff. There is no local CUDA GPU;
numerical qualification, register/spill count and actual speedup remain unproven.
The operator report includes CUDA function resource counts. No model-level
prefill timing is claimed. Default-off launches and arithmetic remain unchanged.
