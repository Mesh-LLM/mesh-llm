# Fused GDN norm and gating for verify rows (2026-10-11)

Status: Opt-in (`MESH_SPECIALIZE_VERIFY_FUSED_GDN=on`, default off). Quality score pending (score-w15 arms `vfg`/`vfgrep`).
Commit: aee6667b5. GPU: RTX 5090 (Carrack GPU0, SM120a). Model: Qwen3.8-27B NVFP4.

## Change

`gdn_norm_gating_ninfer` reads `%ctaid.y` as the row, so one launch covers all verify rows
(grid `[heads, rows, 1]`; row 0 is the decode launch, bit-identical). With the switch on,
verify forwards of 2..=8 rows use the fused norm+gating kernel and skip the separate gating
launches. The fused conv+QKV/Z projection stays rows == 1.

## Measured (w12, MTP4, OUT=256, device pool on, 1 rep)

| Arm | pg19-512 tok/s | md5 | story-128 tok/s | md5 |
| --- | --- | --- | --- | --- |
| pool (default) | 160.50 | 283e9005 | 113.17 | b3f8ab76 |
| vfg | 160.51 | 283e9005 | 116.36 (+2.8%) | 08309b8d |
| vfg + FP8 KV | 160.87 | e7a49718 | 112.28 | 8af72369 |

FP8 KV baseline before: 154.27 / 109.84. `verify_argmax_chain_equal` true for all arms.
The fused kernel keeps FP32 intermediates, so story-128 tokens change; promotion needs the
verify-mode quality score.

Repro: `KNOWLEDGE/evidence/verify-fused-gdn-20261011/w12.sh`.
Evidence: `KNOWLEDGE/evidence/verify-fused-gdn-20261011/w12-vfg-20261011/`.
Rule: one-row fused kernels can usually be made row-aware through the grid y dimension at no
decode cost; the gain at 5 rows is small because the gating launches were already cheap.
