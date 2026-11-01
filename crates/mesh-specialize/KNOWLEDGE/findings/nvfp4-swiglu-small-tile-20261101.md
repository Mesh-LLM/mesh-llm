# NVFP4 SwiGLU small token tile for 65..255 rows: slower (2026-11-01)

`MESH_SPECIALIZE_NVFP4_SWIGLU_SMALL_TILE=t32|t64` (commit 4fae96c1e7, default off) routes the MLP gate/up prefill
of 65..255 rows to the existing 32- or 64-token SwiGLU tile with grid `[channels/8, ceil(rows/tile)]`, mirroring
the promoted down route ([nvfp4-down-t32-20261031](nvfp4-down-t32-20261031.md)). Motivation: at 106 rows the
t128 SwiGLU tile runs 272 CTAs at 107.8 us per launch against NInfer's 73.6 us (prefill106-nsys-5e82392666).

Screen: bundle final-bundle-4fae96c1e7, RTX 5090, BF16 KV, MTP off, 256 outputs, the final-matrix bf16-off
prompts, arms rotated over 5 rounds (`inputs/sws-ab.sh`, evidence
`/data/parity4-evidence-20261025/swsmall-ab-4fae96c1e7`).

| Rows | Arm | Generated IDs vs off | Prefill ratio median | Range |
|---|---|---|---|---|
| 106 | t32 | 5/5 identical | 1.2092 | 1.2005..1.2165 |
| 106 | t64 | 5/5 identical | 1.0823 | 1.0595..1.0939 |
| 512 (control) | t32 | 1/1 identical | 1.0153 | one sample |
| 512 (control) | t64 | 1/1 identical | 1.1540 | one sample |

Rejected; the switch stays default off. Token tiling helps only a kernel that is short of CTAs: the down
projection had 40 CTAs at t128, while gate/up already launches 272 CTAs (more than 170 SMs), so smaller token
tiles only multiply weight-tile reloads. NInfer reaches 73.6 us with the same 272-CTA grid using a 512-thread
(16-warp) tile; closing this gap needs that tile structure, not a different token tile.

The 512-row control is outside the route's 65..255 range, so all three arms launch identical kernels; its
ratios are single samples against one off run and are not evidence of a route effect (the 1.154 reading is
unexplained run-to-run variation). Rerun with pairs before citing any 512 difference.
