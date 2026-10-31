# FP8 prompt producer: Q-staging shared bank conflicts are not the bottleneck (2026-10-31)

ncu (`/data/parity4-evidence-20261025/prefill-attn-ncu-20261031b`, `-20261031d`), chunk 0 grid
(16,24,4), 8K FP8, both sides at the same launch:

| | ours (v3) | NInfer |
|---|---|---|
| duration | 570.7 us | 474.0 us |
| shared bank conflicts | 395,192 | 45 |
| global load sectors | 32.06 M | 9.98 M |
| instructions | 130.7 M | 125.1 M |
| DRAM bytes read | 31.1 M | 30.6 M |

All 78.6 M excess shared wavefronts come from two stores right after the Q E4M3 pack
(`STS [R15]`, `STS [R15+0x4]`, 2-way, 4-byte stores at an 8-byte lane stride). The global sector
excess is the uncoalesced Q load, which 577b99011e fixed.

Candidate (`.omo/notes/pattn-sts.patch`, not committed): one `STS.64` per lane in the vio
`stage_q`. It is EXACT and leaves the layout unchanged. The SASS delta was exactly -2 STS / +1 STS.64.
1872 tests passed. Sanitizers: the operator check is clean under all tools; the FP8 model case is
clean under racecheck and synccheck; memcheck showed the known memcheck-only drift.

Result (`pattn-sts-ab-20261031`, both bundles auto/vio): FP8 8K, 7 pairs, prefill paired median
0.9992 (0.9973-1.0032). FP8 32K is about 1.000. IDs identical. **Rejected: no measurable gain.** The
conflicts occur twice per lane-row in the prologue and do not limit the producer, which is
L1/shared-throughput-bound overall (Memory Throughput 102.9%, IPC 0.72 against NInfer's 0.89).
The remaining chunk-0 gap (~97 us/launch) has to come from the main loop's instruction mix
(+4.5% instructions) or scheduling.
