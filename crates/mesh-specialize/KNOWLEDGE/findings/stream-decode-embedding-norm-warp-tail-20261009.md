# Embedding norm warp-tail reduction (D4), 2026-10-09

`embedding_norm_bf16` (kernels/nvptx/embedding_norm.rs) reduced its 256 partial
sums of squares with a shared-memory tree of 8 levels, one barrier per level.
Strides 16..1 now run as `shfl.sync.down` inside warp 0 after the shared levels
128, 64 and 32. A down-shuffle by `s` pairs lane `t` with `t + s`, the same
pairs as the tree, and `add.rn` is commutative, so the sum is bit-identical.
Barriers per launch drop from 9 to 5. No new switch: the change is exact.

## Results (Carrack GPU0, default env, 256 output tokens)

| Check | Before (Batch A `defbata`) | After |
| --- | --- | --- |
| story-128 tokens (rep 0 md5) | e3266aa9 | e3266aa9 |
| pg19-512 tokens (rep 0 md5) | 44ce928a | 44ce928a |
| decode tok/s story / pg19 | 62.5 / 62.3 | 62.5 / 62.4 |
| `embedding_norm_bf16` eager profile, pg19-512 | ~1.06 ms/token | 8.25 ms / 8 tokens = 1.03 ms/token (82 launches/token) |

ptxas: 22 registers, no spills, 1024 B shared. Evidence:
[stream-decode-d4-20261009](../evidence/stream-decode-d4-20261009/).

## Conclusion

Exact, but worth about 3% of the kernel and nothing measurable end to end. The
kernel is a single CTA per row and is bound by launch latency and the serial
two-pass loop over 5120 columns, not by the reduction. The remaining decode gap
to NInfer (62.4 vs 76.8 tok/s at 512) sits in the weight kernels: in the same
profile `nvfp4_swiglu_a16_act` 4.56 ms/token, `fp8_a16_gdn_conv_decode` 3.14,
`fp8_a16_linear_add_decode` 2.0, `nvfp4_decode_exact_prmt` 1.95 (D1 to D3).
Fusing the norm into its neighbours is the only route to a real saving here.
