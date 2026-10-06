# Stream prefill per-kernel profile (2026-10-06)

Source: `7bbcf0c14` (stream-event launch profiler). xtask
`623e26723b6b64240b40752c04364638819cf61d860d19d24ca5e1a7960c5d1e`, PTX
`0cd1f4caa17a2eaad28719bd352d7a10317ee7672b569fb2f9289706a241e4f6`. Carrack GPU0
(RTX 5090), default stream stack, no env other than the profile switch. Evidence:
[stream-prefill-profile-20261006](../evidence/stream-prefill-profile-20261006/).

## Method

`MESH_SPECIALIZE_STREAM_PROFILE=prefill` makes `qwen-model-bench` run one extra
prefill on a fresh session after the timed repetitions. Each stream launch gets a
start/end event pair on the stream and a synchronize, so timed repetitions are
unaffected but profile totals are larger than timed prefill wall time. Use the
totals to rank kernels, not to compare with tok/s numbers. Graph-captured launches
are not timed.

## Results

story-128 (106 tokens): 2438 launches, 131.98 ms summed.

| Kernel | Grid | Launches | ms | % |
| --- | --- | ---: | ---: | ---: |
| gdn_chunk_finish | 48,72,1 | 288 | 20.7 | 15.7 |
| nvfp4_a4_prefill | 40,1,1 | 56 | 15.4 | 11.6 |
| bf16_linear_decode | 12,106,1 | 96 | 13.2 | 10.0 |
| nvfp4_a4_prefill | 136,1,1 | 112 | 11.3 | 8.6 |
| fp8_prefill_native | 160,4,1 | 48 | 10.3 | 7.8 |
| mlp_silu_product | 7208,1,1 | 64 | 8.3 | 6.3 |
| fp8_prefill_native | 96,4,1 | 48 | 8.0 | 6.0 |
| fp8_prefill_native | 272,4,1 | 16 | 5.8 | 4.4 |
| fp8_a8_prefill_ninfer | 80,1,1 | 72 | 4.9 | 3.7 |
| fp8_prefill_native | 192,4,1 | 16 | 4.2 | 3.2 |
| causal_conv4_bf16 | 4240,1,1 | 48 | 3.7 | 2.8 |
| gdn_chunk_prepare | 48,11,1 | 288 | 3.5 | 2.7 |

pg19-512 (512 tokens): 6038 launches, 458.57 ms summed.

| Kernel | Grid | Launches | ms | % |
| --- | --- | ---: | ---: | ---: |
| gdn_chunk_finish | 48,72,1 | 1536 | 110.3 | 24.0 |
| bf16_linear_decode | 12,512,1 | 96 | 59.6 | 13.0 |
| mlp_silu_product | 34816,1,1 | 64 | 38.9 | 8.5 |
| fp8_prefill_native | 160,16,1 | 48 | 38.1 | 8.3 |
| nvfp4_a4_prefill | 136,2,1 | 112 | 27.7 | 6.1 |
| fp8_prefill_native | 96,16,1 | 48 | 24.2 | 5.3 |
| fp8_prefill_native | 272,16,1 | 16 | 20.7 | 4.5 |
| gdn_chunk_prepare | 48,11,1 | 1536 | 18.8 | 4.1 |
| nvfp4_a4_prefill | 40,2,1 | 56 | 18.0 | 3.9 |
| causal_conv4_bf16 | 20480,1,1 | 48 | 17.3 | 3.8 |
| fp8_prefill_native | 192,16,1 | 16 | 15.0 | 3.3 |
| nvfp4_quantize_bf16 | 557056,1,1 | 56 | 14.9 | 3.2 |

wiki-2k did not run: `qwen-model-bench` caps prompts at 512 tokens
(`packages/qwen3_8_27b/model_benchmark.rs`). Profiling 2K/8K needs the profile
pass wired into `qwen-chunked-bench`.

## What the table says

- `gdn_chunk_finish` is the largest cost and grows with prompt length. The GDN
  chunk kernels launch once per 16-row chunk per GDN layer (32 chunks x 48 layers
  = 1536 launches at 512 tokens). Ninfer's chunked GDN MMA solve is the first port.
- `bf16_linear_decode` is the GDN `in_proj_a`/`in_proj_b` projection
  (`stream_forward/layers.rs` lines 112-113). It runs a per-row GEMV that rereads
  the 48x5120 weight for every row, about 0.62 ms per launch at 512 rows. A
  row-tiled or MMA projection, with a and b in one launch, is second.
- `mlp_silu_product` is a separate elementwise pass after gate/up. Fusing it into
  the gate/up epilogue (Ninfer's SwiGLU path) is third.
- `fp8_prefill_native` still runs four projection shapes and costs more than
  `fp8_a8_prefill_ninfer`. Moving those shapes to the A8 kernel is fourth.
