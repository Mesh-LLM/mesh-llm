# Native GDN convolution layout (2026-10-10)

The loader now uploads NInfer's depthwise convolution weights unchanged. NInfer
stores them tap-major, `[4, 10240]` BF16. We used to transpose them to
channel-major `[10240, 1, 4]` at load time with `Transform::Conv`; that
transform is gone.

## Change

- `native_views/mapping.rs` binds `{layer}.linear_attn.conv1d.weight` as a
  `Transform::Copy` view with shape `[4, 10240]`.
- Every reader indexes `weight[tap * channels + channel]`:
  `causal_conv4_bf16`, `causal_conv4_ninfer_prefill` (one `u32` gives both
  channels of a pair for a tap), `fp8_a16_gdn_conv_decode` (taps strided by
  `channels`), and `reference/causal_conv4.rs`.
- The native inventory contract expects `[4, 10240]`. The Hugging Face
  checkpoint contract still expects `[10240, 1, 4]`; that path is not used by
  the native benches and would need its own transpose before these kernels.

Only two loader transforms remain: `Copy` and the FP8 Q/gate row interleave.

## Results (Carrack, RTX 5090)

Token-identical to the channel-major build on every check:

| Check | Tokens | Speed |
| --- | --- | --- |
| Decode story-128 / pg19-512, 256 tok | e3266aa9 / 44ce928a | 63.00 / 62.88 tok/s |
| Prefill story-128 / pg19-512 | f85b8435 / fc866aa3 | 3,380 / 8,368 tok/s |
| MTP4 story-128 / pg19-512, 256 tok | 2ccc9624 / b6696b46, chain equal | 89.1 / 114.2 tok/s |

Sanitizers on `causal_conv4*` and `fp8_a16_gdn_conv*` (decode stream path,
graphs off): memcheck, synccheck and racecheck all exit 0.

Evidence: [native-gdn-conv-layout-20261010](../evidence/native-gdn-conv-layout-20261010/).
