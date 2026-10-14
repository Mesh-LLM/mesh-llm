# FP8 A8 tail-wave split-K analysis — 2026-10-14

## Decision

Item 3 is **CLOSED as written; not implemented**. No code was changed for this
candidate, no GPU run was performed, and no gain is claimed.

## NInfer rule

At pinned NInfer `d44ab584`, `src/ops/linear/fp8/fp8_a8_tma_mma.cuh:24-50`
defines the plan and `:218-315` implements reduction and launch.
`src/ops/linear/fp8/fp8_schedule.cuh:195-208` defines
`Fp8A8TmaSplitKSchedule<Tma, WaveCtas=170, MaxParts=4, ReductionBlocks>`.
Let `tail = tiles % 170`. Split only when `tail != 0`, `tail <= 85`, and
`min(4, K/BlockK) >= 2`. Then `split_ctas = min(170, tail*parts)`. A separate
reduce kernel sums FP32 partials in part order.

## Per-op evidence

The `evidence/prefill-attribution-20261014` per-op grids use 99,392 B of shared
memory, hence 1 CTA/SM on the 170-SM GPU.

| Op | Grid | Tail | Eligible | Per call 8K/32K us | Calls 8K/32K |
| --- | ---: | ---: | --- | ---: | ---: |
| FP8 paired GDN QKV/Z t128r256_pair | 1024 | 4 | yes | 507.6/503.4 | 192/768 |
| FP8 O + MLP down t128r256 N=5120 | 320 | 150 | no | 209.2/207.6 | 288/1152 |
| FP8 gate/up SwiGLU swiglu_mxf8 | 8704 | 34 | arithmetically yes; NInfer has no split for fused path | 1457.8/1431.8 | 32/128 |
| FP8 attn Q/gate t128r256 | 768 | 88 | no | 370.0/366.8 | 64/256 |
| FP8 attn K/V pair | 128 | 128 | no | 71.6/71.5 | 64/256 |

The attribution's 3.54/14.07 ms ceiling is O/down total × (1 − 320/340).
It assumes perfect packing of an op NInfer's rule never splits (tail 150 > 85),
so the ceiling does not apply.

## Deferred candidate

The re-scoped candidate is the QKV/Z pair; it is deferred and not started.
Full tail removal gives a ceiling of 13.9 ms at 8K and 55.2 ms at 32K. A more
realistic estimate, about 0.75 of a wave saved per call, is 10.4 ms at 8K
(1.6% of 650.4 ms) and 41.4 ms at 32K (1.1% of 3711.7 ms), before reduce
overhead and assuming uniform CTA time. It changes summation order, so tokens
would change and a quality gate would be required. The all-CTA split-K precedent
(`MESH_SPECIALIZE_FP8_PREFILL_SPLITK`,
`findings/stream-prefill-fp8-splitk-20261010.md`) was 5.6–12% slower with
changed tokens. `MESH_SPECIALIZE_FP8_PREFILL_TAIL_SPLITK`, planned at
`optimization-continuation-20261013.md:278`, does not exist in code.

The NInfer source locations marked UNVERIFIED at
`optimization-continuation-20261013.md:336,342` are now verified above.
