# NInfer NVFP4 activation quantize port (2026-10-08)

`nvfp4_quantize_ninfer` replaces `nvfp4_quantize_bf16` as the default NVFP4 activation
quantizer for every NVFP4 projection, the fused SwiGLU prefill and the fused down-projection
linear-add. It follows NInfer `src/ops/linear/nvfp4/nvfp4_a4_quantize.cuh` and
`nvfp4_codec.cuh`: one thread per 16-value group, 256 threads per block, two 16-byte loads,
hardware `cvt.rn.satfinite.e4m3x2.f32` for the group scale, one 8-byte code store. The old
kernel used one warp per group with half the lanes idle, table searches and byte stores.

The arithmetic matches the old kernel bit for bit: the same scale formula, the same zero-scale
substitute (`0x20`), division by the effective scale, and E2M1 ties-to-even thresholds. The
`effective` f32 output is still written so both kernels fill the same slots.

xtask 178057397bdd0bb6febfd36ff04349afb708a687eb3c8466a1af55d103670f8b, PTX
a79d377be50d3bc89bbb849eb9e72655fb838873b82a83f2e6866b0f2ed63485. Carrack GPU0 (RTX 5090).
Evidence: [stream-nvfp4-quantize-20261008](../evidence/stream-nvfp4-quantize-20261008/).

## What changed

| Env | Default | Alternative | Applies to |
| --- | --- | --- | --- |
| `MESH_SPECIALIZE_NVFP4_QUANTIZE_SCHEDULE` | `ninfer` | `warp` (old `nvfp4_quantize_bf16`) | every NVFP4 activation quantize; falls back to `warp` when the input is not 16-byte aligned or codes are not 8-byte aligned |

ptxas: `nvfp4_quantize_ninfer` 33 registers, no stack frame, no spills. A first build kept the
eight input words in an array and needed a 56-byte local frame; the committed version keeps
them in named registers.

## Correctness

Generated tokens match the `warp` control exactly on every run: story-128 and pg19-512 with
256 outputs (forward and reverse order), wiki-2k and pg19-8k with 2048-row chunks. Because the
output is bit-identical, no new quality-gate score run was needed.

compute-sanitizer with kernel filter `nvfp4_quantize_ninfer` on story-128: memcheck 0 errors,
synccheck 0 errors, racecheck 0 hazards.

## Performance

Prefill tok/s, medians across repetitions and both orders.

| Prompt | `warp` | `ninfer` (default) | Change |
| --- | --- | --- | --- |
| story-128 (106 tokens) | 2029-2030 | 2187-2189 | +8% |
| pg19-512 | 4799-4818 | 5834-5837 | +21% |
| wiki-2k, 2048-row chunks | 5745-5750 | 7242-7245 | +26% |
| pg19-8k, 2048-row chunks | 5436-5437 | 6762-6767 | +24% |

Decode is unchanged (62.2-62.3 tok/s at 106/512).

## Profile after the port

pg19-512 prefill: 1254 launches, 90.3 ms (108.8 ms before). The down-projection input
quantize went from 14.9 ms (`nvfp4_quantize_bf16` grid 557056) to 0.65 ms (grid 2176), and the
MLP input quantize from 4.5 ms to 0.33 ms. story-128: 50.6 ms (54.3 ms before).
`fp8_quantize_bf16` (232 launches, 4.5 ms) is now the largest quantize cost.
