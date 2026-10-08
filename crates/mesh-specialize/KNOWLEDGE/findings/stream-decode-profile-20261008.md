# Stream decode per-kernel profile (2026-10-08)

`MESH_SPECIALIZE_STREAM_PROFILE` gains a `decode` phase. After the timed
repetitions, the bench runs one unprofiled prefill in a fresh session, then times
eight greedy M=1 forwards under the launch profiler. It requires
`MESH_SPECIALIZE_EXECUTION=stream` and `MESH_SPECIALIZE_DECODE_GRAPH=off`, because
the profiler times eager launches only. Each launch is followed by a sync, so the
totals rank kernels; they are not graph wall time. The bench must ask for at least
10 output tokens (`--output-tokens 16` here), since the runner sizes its RoPE table
from the bench output count.

xtask 7a97119b, PTX f2cb68bc. Carrack GPU0 (RTX 5090).
Evidence: [stream-decode-profile-20261008](../evidence/stream-decode-profile-20261008/).

## Totals

| Prompt | Launches | Per token | GPU ms (8 tokens) | ms per token |
| --- | --- | --- | --- | --- |
| story-128 | 6320 | 790 | 141.3 | 17.7 |
| pg19-512 | 6320 | 790 | 141.3 | 17.7 |

Timed graph decode on the same build runs 61.4-61.6 tok/s (16.2 ms per token).
NInfer MTP0 BF16 decode is 76.9 tok/s (13.0 ms per token). The gap is 3.2 ms per token.

## Ranking (8 tokens)

| Kernel | Grid | Launches | ms | Per launch |
| --- | --- | --- | --- | --- |
| nvfp4_swiglu_a16_act | 2176 | 448 | 36.4 | 81 us |
| fp8_a16_gdn_conv_decode | 1024 | 384 | 25.1 | 65 us |
| fp8_a16_linear_add_decode | 320 | 576 | 16.0 | 28 us |
| nvfp4_decode_exact_prmt | 1280 | 448 | 15.6 | 35 us |
| embedding_norm_bf16 | 1 | 656 | 8.5 | 13 us |
| fp8_a16_decode | 1088 | 128 | 7.8 | 61 us |
| fp8_a16_head_mma | 15520 | 8 | 6.0 | 750 us |
| fp8_a16_decode | 768 | 128 | 5.3 | 41 us |
| attention_split_decode_bf16 | | 128 | 3.9 | 30 us |
| gdn_recurrent_ninfer | 48,1,8 | 384 | 3.0 | 8 us |
| fp8_a16_decode | 64 | 256 | 2.6 | 10 us |
| gdn_gated_rms_norm | 48 | 384 | 2.1 | 5 us |
| nvfp4_quantize_ninfer | 5 | 448 | 1.75 | 4 us |

Everything else is under 1.6 ms over eight tokens.

## Reading

Weight streaming dominates. At about 1.79 TB/s, the ideal times and the achieved
fractions are:

| Work per layer | Bytes | Ideal | Measured | Fraction |
| --- | --- | --- | --- | --- |
| NVFP4 gate+up+SiLU | 94.6 MB | 53 us | 81 us | 65% |
| NVFP4 down | 47 MB | 26 us | 35 us | 75% |
| FP8 GDN qkv+z with conv | 84 MB | 47 us | 65 us | 72% |

Per-launch numbers include the profiler sync, so the graph-replay fractions are
somewhat higher. Next decode targets, in order of size:

1. NVFP4 A16 SwiGLU decode (`nvfp4_swiglu_a16_act`) at 65% of bandwidth. Port NInfer's
   `linear_swiglu/nvfp4` decode kernel.
2. FP8 GDN conv decode and FP8 A16 linear-add decode. Compare with NInfer
   `gdn_input_proj/fp8` and `linear_add/fp8` decode.
3. `embedding_norm_bf16` runs as a single CTA 82 times per token (about 1.1 ms per token
   eager). A multi-CTA norm, or folding it into the next projection, removes most of it.
4. Greedy head: `fp8_a16_head_mma` 0.75 ms per token. NInfer fuses head and top-k
   (`linear_topk`).
