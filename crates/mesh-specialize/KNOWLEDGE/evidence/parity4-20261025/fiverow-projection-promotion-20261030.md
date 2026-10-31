# Five-row verify FP8 projection segments: promotion evidence, 2026-10-30

Unset `MESH_SPECIALIZE_FIVEROW_PROJ` now launches `fp8_a16_small_t_w4v16_segments` for the two
measured five-row K=5120 segment sets (GDN `qkv`+`z`, attention `q`+gate/`k`/`v`); `admits()` keeps
every other shape on the existing launches. `off` keeps the pair/single launches as the control.
The entry keeps `fp8_a16_small_t_w16s1`'s sixteen K-slice chains and pairwise reduction per output,
so results are bit-identical (EXACT), on NInfer's 128-thread
`Fp8A16SlicedKMmaSchedule<4,16,7,...>` CTA (64 registers, 0 spill, 8 KiB shared, 8 CTAs/SM), so the
1024/896 row tiles fit one wave instead of 2+ waves of 512-thread CTAs.

Cause (`findings/fiverow-projection-20261030.md`): five-row GDN QKV/Z ours 53.79 vs NInfer 52.79 us
per layer with non-overlapping distributions (~98% of that projection gap), from occupancy waves.

Decode A/B (Carrack GPU0, MTP4 pg19-8k, 256 outputs, 7 alternating pairs per KV;
`/data/parity4-evidence-20261025/fiverow-20261030b`, bundle f001625a15 + patch):

| KV | Verify ms/round | Decode round | IDs / rounds / acceptance |
|---|---|---|---|
| BF16 | 0.9957 [0.9922, 0.9961] | 0.9963 [0.9911, 0.9978] | identical 7/7 |
| FP8 | 0.9949 [0.9942, 0.9950] | 0.9957 [0.9952, 0.9959] | identical 7/7 |

Operator `fiverow-projection-check` passed (bitwise vs current entries plus independent oracle).
Safety: `/data/parity4-evidence-20261025/san3-20261030` (synccheck, racecheck, memcheck).
Host gates: fmt, mesh-specialize lib tests, clippy.
