# FP8 target: FP8 draft KV vs BF16 draft KV with grouped MTP attention (2026-10-31)

Under an FP8 target cache the draft defaults to FP8 K/V (`MESH_SPECIALIZE_MTP_DRAFT_FP8_KV`). Stage 3
chose that because it saved 0.61 ms/round at 32K against the old BF16 draft attention. The question
was whether the new grouped-MMA BF16 draft attention (`MESH_SPECIALIZE_MTP_ATTENTION`) reverses that.

Config-only A/B: arm `fp8kv` (DRAFT_FP8_KV=on, MTP_ATTENTION=off), arm `bf16att` (DRAFT_FP8_KV=off,
MTP_ATTENTION=on). FP8 KV, MTP4, 256 outputs, capacity 40960, graphs auto. 4 alternating pairs per
context. Bundle 60197e8029. Evidence: `/data/parity4-evidence-20261025/fp8draft-20261031`.

| Context | Decode ms/round fp8kv -> bf16att | Paired ratio (median, range) | Draft delta | Rounds / accepted |
|---|---|---|---|---|
| pg19 8192 | 16.793 -> 16.746 | 0.9972 (0.9971-0.9981) | -0.029 | 89 / 166, identical |
| wiki 32767 | 17.426 -> 17.446 | 1.0011 (1.0009-1.0014) | +0.047 | 65 / 190, identical |

Both arms were deterministic, and acceptance was identical in every pair.

The draft KV high-water mark was 160 MiB for BF16 against 82 MiB for FP8 (+78 MiB). Total peak went
from 24.93 GB to 25.01 GB.

**Decision: keep FP8 draft KV as the default under an FP8 target.** BF16 wins at 8K but loses at
32K, where FP8's halved K/V read traffic matters more. The draft cache format is fixed per
session at capacity, not per request length, so it cannot follow the crossover. It also costs
memory where we are already above NInfer. The remaining FP8 draft gap needs a non-spilling FP8
grouped draft attention kernel, not a cache-format change. The earlier FP8 attempt was withdrawn
because it spilled.
