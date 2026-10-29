# NVFP4 shared verify kernels: weight prefetch

Model-shape ncu (pg19-8k, MTP4 verify, canonical target; evidence
`/data/parity4-evidence-20261025/verify-bw-ncu-nvfp4-20261029`): the T5 entry
uses 165-168 registers, so one 256-thread CTA fits per SM (theoretical and
achieved occupancy 16.7%). Top stall samples sit on the first consumer of an
activation load and on the E2M1 unpack. A 128-register cap spills 844 B
(SwiGLU T5) and was rejected.

Change: `project` takes `const PREFETCH`. When set, the next phase pair's
`load_weights` is issued before the current pair's activation loads and
decode, so two pairs of weight loads are in flight. Operands, FMA order,
reductions and stores are unchanged. Entries with PREFETCH=false load at the
same point as before and compile to the same register counts.

Operator A/B, 3 alternating rounds, all 12 runs 75/75 bit-identical
(`/data/parity4-evidence-20261025/nvfp4-pipe-operator/score.json`), median
new/old: SwiGLU T1 1.036, T2 0.972, T3 1.190, T4 0.793, T5 0.679;
down T1 0.987, T2 0.884, T3 1.257, T4 1.015, T5 0.890. PREFETCH is on only
where every round improved: SwiGLU T2/T4/T5, down T2/T5. ptxas with
PREFETCH: SwiGLU T5 235 registers, down T5 233, 0 spill. T3 regressions are
retained as negative evidence.

The ncu "uncoalesced global access" rule (49% excessive sectors) refers to
the activation loads: each lane reads 32 contiguous bytes as two 16-byte
`ld.global.v4.u32`, so each instruction uses half of every sector it touches
and its partner instruction uses the other half. Activations are at most
5 x 17408 BF16 (174 KB) and stay L2-resident; DRAM traffic is the weight
stream, whose 8-byte code loads are contiguous per warp. Merging the two
activation loads would reduce L1/L2 requests, not DRAM bytes, so it is not
treated as a bandwidth lever.

Request A/B (7 alternating pairs, IDs and acceptance identical in every pair): BF16 request 0.9569, decode 0.9367; FP8 request 0.9526, decode 0.9352. Evidence: `nvfp4-shared-prefetch-request-ab.json`.

Two-pair lookahead was tried and rejected (`nvfp4-prefetch-depth2-negative.json`).
A generic depth loop changed codegen of unchanged entries and regressed them;
a SwiGLU-T5-only path was 0.944 at operator level but 1.0101 at request level
(BF16, all 7 pairs slower), so one-pair prefetch remains the shipped form.

Post-prefetch model-shape ncu (`verify-bw-ncu-nvfp4-prefetch-20261029`, same
workload as before): SwiGLU T5 duration 161 -> 121 us, DRAM 36-46% -> 48%;
down T5 68 -> 62 us, DRAM 41-42% -> 45-47%. Bandwidth use improved but is
well short of 80%; the remaining gap is carried by the NInfer verify-kernel
study.
