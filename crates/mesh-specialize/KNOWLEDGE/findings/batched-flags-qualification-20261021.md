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

## Quality (verify-mode NLL, corpus `ninfer-ppl-1m-v1-slice12k`, 512/256, 49,148 targets)

BF16 KV, all five flags ON against OFF (`run/early-cmp-bf16.json`, comparator
`compare_scores.py`, before the repeat arm):

| Row | Value | Threshold | Status |
| --- | --- | --- | --- |
| Mean NLL, overall | 1.613778 vs 1.614107, -0.0204% | <= +0.5% | PASS |
| Chinese reference | -0.0017% | <= +1% | PASS |
| English long form | -0.0110% | <= +1% | PASS |
| English reference | -0.0276% | <= +1% | PASS |
| NInfer code | -0.0784% | <= +1% | PASS |
| Targets losing > 2 nats | 0.0 | < 0.1% | PASS |
| Full-logit determinism | ON and ON-repeat full-logit hashes identical (`run/early-cmp-bf16-rep.json`) | identical hashes | PASS |
| NLL vs NInfer (same KV, e31bc99b reference) | see verdict note below | <= +0.1% | PASS (pinned ref) |

Reported, not gated: top-1 agreement 99.15%, mean KL 4.46e-4, p99.9 KL
0.0102. The CHANGED set lowers NLL slightly in every domain, so the BF16
token divergences above cost no prediction quality.

FP8 KV, all applicable flags ON (session reuse, FP8-KV verify MMA, down-add,
FP8 SwiGLU) against OFF (`run/early-cmp-fp8.json`, before the repeat arm):

| Row | Value | Threshold | Status |
| --- | --- | --- | --- |
| Mean NLL, overall | 1.614630 vs 1.614704, -0.0046% | <= +0.5% | PASS |
| Chinese reference | +0.0016% | <= +1% | PASS |
| English long form | +0.0034% | <= +1% | PASS |
| English reference | +0.0051% | <= +1% | PASS |
| NInfer code | -0.0694% | <= +1% | PASS |
| Targets losing > 2 nats | 0.0 | < 0.1% | PASS |
| Full-logit determinism | ON and ON-repeat full-logit hashes identical | identical hashes | PASS |
| NLL vs NInfer (same KV, e31bc99b reference) | see verdict note below | <= +0.1% | PASS (pinned ref) |

Reported, not gated: top-1 agreement 99.02%, mean KL 6.22e-4, p99.9 KL
0.0168. The early FP8 MTP4 8K divergence at token 4 costs no prediction quality;
the largest domain increase is +0.005%, 200x inside the +1% budget.

Batch verdicts (`run/quality.json`, `run/cmp-{bf16,fp8}-verify.json`):
BF16 PASS, FP8 PASS, every gated row PASS, every arm rc 0. Against the pinned
NInfer reference (e31bc99b, 2026-09-28) the candidate is lower by 0.43% (BF16)
and 0.42% (FP8). The ON arm is 1.613778 vs NInfer 1.620777 (BF16), and
1.614630 vs 1.621410 (FP8). That reference predates NInfer `64d10fbf`
(updated 2026-10-21); `followup.sh` regenerates both references at
`64d10fbf` and reruns this row.

## Paired timing, prefill profile

PENDING.

kb: this entry.
