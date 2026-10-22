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
`MESH_SPECIALIZE_KV_FP8_GROUPED=on`; prompt-direct conflicts. This lane owns
`attention_kv_append_fp8_hadamard_prompt`, which encodes only the newly appended
K scratch rows, and skips the ordinary K encode and whole-prefix K/V decode.
The integrator must wire m3's rotated append for decode/verify and all its
rotated readers. Setting the grouped environment variable alone in this isolated
lane does not install those readers. Do not run mixed unrotated/rotated sessions.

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
