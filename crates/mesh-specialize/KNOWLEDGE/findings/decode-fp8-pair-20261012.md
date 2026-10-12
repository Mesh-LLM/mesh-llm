# Paired decode K/V FP8 projections

Status: Default since this commit series (feature 6595fe405, default flip after w28).
Model: Qwen3.8-27B NVFP4, RTX 5090 (Carrack GPU0), BF16 KV.
Switch: `MESH_SPECIALIZE_DECODE_FP8_PAIR=on|off` (default `on`).

Change: decode (rows == 1) attention K and V share one input, so they now run as one
`fp8_a16_decode_pair` launch. Blocks below `ceil(n0/16)` handle K, the rest handle V. The per-row
arithmetic matches `fp8_a16_decode`.

| Arm | Decode pg19-512 | Decode story-128 | MTP4 pg19-512 | MTP4 story-128 |
| --- | --- | --- | --- | --- |
| off | 72.48 / 72.50 | 72.66 / 72.66 | 169.20 | 124.10 |
| on | 73.17 / 73.16 | 73.35 / 73.34 | 169.21 | 124.12 |

Tokens are identical in every arm: decode 9969b648/075581b5, MTP4 8c845ed3/498f1b82.

Evidence: KNOWLEDGE/evidence/decode-fp8-pair-20261012 (w28).
Rule: launch count matters for decode's small projections. Pairing 1024-row K and V saves about
9 us per attention layer.
