# Decode weight kernels: static width and load-path trials (2026-10-09)

Batch B decode work on the two largest M=1 weight kernels. One change kept
(9b4933090), three reverted. Evidence: `evidence/stream-decode-d1-20261009/`
(`drun.sh`, per-trial `tok/` 256-token decode benches and `prof/` eager decode
profiles, 8 tokens, pg19-512 and story-128).

## Reference

NInfer d44ab584 cold op benches, RTX 5090 GPU0:

| Op | NInfer | Ours (eager profile) |
|---|---:|---:|
| NVFP4 SwiGLU N34816 K5120 A16 T1 | 65 us | 79 us (`nvfp4_swiglu_a16_act`, 56/token) |
| FP8 GDN input proj + conv T1 (`ninfer_gdn_input_proj_bench --format fp8 --fp8-policy a16 --cache cold --execution eager`) | 53.2 us (T2 55.0, T5 55.0) | 65 us (`fp8_a16_gdn_conv_decode`, 48/token) |

Both NInfer kernels use the same schedule and the same per-lane arithmetic as
ours (`Nvfp4A16GemvSchedule<8,2,16,4,Direct,Default,2>` and
`Fp8A16GemvSchedule<8,2,8,4,Default,2,2>`). The structural differences are a
static K, plain (non-`.nc`) code loads, `__launch_bounds__(threads, 2)`, and the
weight layout: NInfer interleaves the gate and up rows and uses swizzled M128x4
scales, while ours keeps two row-major matrices.

## Trials

All trials give bit-identical tokens: rep-0 md5 story-128 `e3266aa9`, pg19-512
`44ce928a`.

| Trial | Change | Decode tok/s story / pg19 | Kernel total, 8 tokens | Result |
|---|---|---:|---:|---|
| baseline (D4) | none | 62.51 / 62.38 | swiglu 36.44 ms, gdn conv 25.12 ms | |
| d1 | SwiGLU static K=5120 path, ten phases in order | 63.03 / 62.90 | swiglu 35.33 ms | kept, 9b4933090 |
| d1b | SwiGLU code loads `ld.global.nc` -> plain `ld.global` (NInfer `Default` cache) | 63.04 / 62.91 | swiglu 35.42 ms | no gain, reverted |
| d1c | SwiGLU software prefetch of phase i+1 loads before phase i FMAs (64 regs) | 62.33 / 62.18 | swiglu 36.82 ms | slower, reverted |
| d2a | FP8 decode mainloop fully unrolled for static K=5120 (shared by gdn conv, linear_add, decode) | 58.63 / 58.53 | gdn conv 32.46 ms, linear_add 16.34 ms | slower, reverted |

Our PTX has no `.maxntid` or `.minnctapersm` directives. At 48 to 64 registers
and 256 threads, occupancy already permits more than two CTAs per SM, so a
launch-bounds hint was not tried.

## Remaining gap

- SwiGLU: 79 vs 65 us per launch, about 0.8 ms/token. The remaining untested
  difference is the weight layout: interleaved gate/up rows and swizzled scales
  instead of two row-major streams. This needs a weight repack.
- GDN conv: 65 vs 53 us per launch, about 0.6 ms/token. The lane-0 epilogue is
  small, two rows per warp. NInfer fuses the QKV and Z rows into one static
  geometry. Ours uses separate QKV and Z pointers with a dynamic N/K mainloop.
  Full static unrolling made it slower.
