# Batched default-off flag qualification, 2026-10-21

Status: IN PROGRESS. One Carrack window qualifies five default-off flags together
(ALL-ON against ALL-OFF), and isolates only the flags that fail. No default changes.

## Stack

| Flag | Commit | Arithmetic | Operator check |
| --- | --- | --- | --- |
| `MESH_SPECIALIZE_MTP_SESSION_REUSE` | `c9c30bae4` | EXACT | none (no kernel) |
| `MESH_SPECIALIZE_VERIFY_ATTENTION_MMA` (existing, BF16 KV) | `597d9eb3c` | CHANGED | `verify-attention-mma-check` |
| `MESH_SPECIALIZE_KV_FP8_VERIFY_MMA` (FP8 KV) | `a25047798` | CHANGED | `kv-fp8-verify-mma-check` |
| `MESH_SPECIALIZE_VERIFY_DOWN_ADD` | `ebb488ba0` | CHANGED | `verify-down-add-check` |
| `MESH_SPECIALIZE_VERIFY_FP8_SWIGLU` | `ebb488ba0` | CHANGED | `verify-fp8-swiglu-check` |

## Provenance

- Source `git archive` at `ebb488ba0`, sha256 `f66b279c0c6b...227b0c`.
- Carrack `xtask` sha256 `4835495a57fc...8317d`.
- `probes.ptx` sha256 `2132563ad16c...724f`.
- 81 Linux library tests pass.
- Root `~/dev/mesh/worktrees/batch-flags-20261021-ebb488ba0` on Carrack.
- RTX 5090, GPU0.
- Model sha256 `74d2c571...7d82`.
- ptxas register and spill results (sm_120a):

| Kernel | Registers | Spill |
| --- | --- | --- |
| `nvfp4_verify_down_add` | 64 | 0 |
| `fp8_verify_swiglu_w4s1` | 48 | 0 |
| `attention_split_fine_fp8_mma` | 169 | 0 |
| `attention_split_fine_fp8_mma_position` | 175 | 0 |
| `attention_split_fine_bf16_mma` | 175 | 0 |

- GPU window opened after a 15-minute idle gate at 22:54:32Z.
- `ninfer-qwen38.service` was already stopped by the user at 22:29Z, so the
  runner restores it to stopped.

## Operator checks (PASS, all four)

| Kernel | 8K keys | 32K keys | Max abs vs control |
| --- | --- | --- | --- |
| BF16 verify MMA vs v2 (rows 5) | 48.48 vs 73.12 us (0.663x) | 133.82 vs 203.42 us (0.658x) | 6.8e-8 |
| FP8-KV verify MMA vs v1 (rows 5) | 83.33 vs 568.66 us (0.147x) | 218.3 vs 2186.4 us (0.100x) | 7.2e-8 |

`verify-down-add-check` and `verify-fp8-swiglu-check`: `all_passed=true`
against independent FP64 references (correctness only; no timing in these checks).

## Selection

`selection.json`: every applicable flag selected and dispatched only in the ON
arm, for both BF16 and FP8 KV.

ON-arm counts for MTP4 pg19-8k with 2 repetitions:

| Flag | Count |
| --- | --- |
| Session reuse | 6 reused requests |
| BF16 verify MMA | 64 dispatches |
| Down-add | 224 dispatches |
| FP8 SwiGLU | 32 dispatches |

Unpaired signal from the selection runs. This is not a speed claim; see the
paired gate below.

| Cell | OFF sequence wall | ON sequence wall | OFF decode | ON decode |
| --- | --- | --- | --- | --- |
| mtp4 BF16 8K | 2.56 s | 2.24 s | 144.9 tok/s | 163.3 tok/s |
| mtp4 FP8 8K | 3.03 s | 2.24 s | 111.5 tok/s | 163.7 tok/s |

## Identity (PASS for the EXACT flag)

`identity.json`: 24 rows, every run rc 0, 256 generated IDs, two repetitions per arm.

`MESH_SPECIALIZE_MTP_SESSION_REUSE` alone (the only EXACT flag) produced
bit-identical IDs and repeat-stable output in all 12 cells: BF16 and FP8 KV,
MTP1 and MTP4, at pg19-512, pg19-8k, and wiki-32k.

All five flags on (the CHANGED set) diverge from OFF in 8 of 12 cells. Every
divergence repeats at the same token in both repetitions.

| KV | Mode | 512 | 8K | 32K |
| --- | --- | --- | --- | --- |
| BF16 | MTP1 | identical | 89 | identical |
| BF16 | MTP4 | 28 | 79 | identical |
| FP8 | MTP1 | 134 | 31 | 227 |
| FP8 | MTP4 | 118 | 4 | 227 |

The BF16 MTP4 positions (28, 79) are exactly where
`VERIFY_ATTENTION_MMA` alone diverged in its 2026-10-17 run. Divergence for
CHANGED flags is gated by verify-mode NLL, not identity.

## Quality, paired timing, prefill profile

PENDING.

kb: this entry.
