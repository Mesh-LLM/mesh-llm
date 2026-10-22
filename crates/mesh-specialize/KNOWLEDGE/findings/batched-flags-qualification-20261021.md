# Batched default-off flag qualification, 2026-10-21

Status: IN PROGRESS (operator, selection, identity, quality and paired timing complete; prefill isolation and the matched NInfer comparison pending). One Carrack window qualifies five default-off flags together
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

## Paired timing (7 AB/BA pairs per cell, all applicable flags ON vs OFF)

Receipts: `evidence/batched-flags-20261021/run/{samples.jsonl,report.json,gate.json}`. Each cell
shows OFF -> ON medians, the median paired ratio with a log-t 95% CI, and the gate verdict
(`+` means improvement supported).

| Cell | Full request ms | Decode tok/s | Target prefill ms |
| --- | --- | --- | --- |
| MTP4 BF16 512 | 1491.1 -> 1458.2, 0.978 [0.976, 0.979] PASS+ | 193.7 -> 181.1, 0.935 FAIL | 43.7 -> 43.6, 0.999 PASS+ |
| MTP4 BF16 8K | 2559.1 -> 2238.1, 0.874 [0.874, 0.875] PASS+ | 142.2 -> 160.3, 1.127 PASS+ | 635.1 -> 640.2, 1.007 FAIL |
| MTP4 BF16 32K | 4993.2 -> 4821.2, 0.965 [0.964, 0.966] PASS+ | 174.2 -> 180.6, 1.037 PASS+ | 3396.5 -> 3401.3, 1.002 FAIL |
| MTP4 FP8 512 | 1502.7 -> 1413.6, 0.941 [0.940, 0.941] PASS+ | 184.3 -> 187.1, 1.015 PASS+ | 44.1 -> 43.9, 0.997 PASS+ |
| MTP4 FP8 8K | 3033.7 -> 2237.0, 0.737 [0.736, 0.738] PASS+ | 110.0 -> 160.8, 1.462 PASS+ | 640.8 -> 644.0, 1.005 FAIL |
| MTP4 FP8 32K | 7197.6 -> 5156.7, 0.716 [0.716, 0.717] PASS+ | 69.3 -> 149.4, 2.156 PASS+ | 3442.6 -> 3442.6, 0.999 PASS |
| MTP0 BF16 512 (null control) | 3380.2 -> 3380.8, parity | 76.4 -> 76.4, parity | 43.6 -> 43.6, PASS |

Full request improves with CI support in all six MTP4 cells. MTP0 is an exact null control:
every flag acts only on verify/MTP and records 0 dispatches in plain decode.

The overall gate verdict is FAIL because of two kinds of row:

1. BF16 512 decode, 0.935. This is not a slower round: median MTP4 round cost is 17.57 vs
   17.52 ms. Draft acceptance fell from 0.602 to 0.554 because the CHANGED arithmetic shifts
   the greedy text, which identity diverges from at token 28. At 8K acceptance rose instead,
   from 0.431 to 0.503. Where acceptance is identical (32K, both KV dtypes) every round is
   cheaper: BF16 -3.9%, FP8 -55.4%.
2. Target prefill +0.2..0.7% at BF16 8K, BF16 32K and FP8 8K. None of these flags runs in
   prefill. A host probe ruled out arena layout: with both epilogue lifetime extensions
   applied, 0 of 121 buffers move and the arena size is identical at 2048/512/5 rows.
   Per-flag isolation (prefill-only, BF16 MTP4 8K, 7 pairs) is in progress.

The `profile` phase (current-default prefill attribution) did not run. Its runner requested 1
output token and the benchmark requires 2..=512, so the request was rejected. This is a runner
defect, not a product one.

## NInfer `64d10fbf` quality references

`ninfer-perplexity` was built out-of-tree at `64d10fbf` (sha256 `6c7112fb...`) and run on the
same corpus at 512/256 with 49,148 targets. BF16 mean NLL is 1.620572 (the e31bc99b reference
was 1.620777). FP8 mean NLL is 1.620859 (was 1.621410). `compare_scores` against these gives
BF16 PASS and FP8 PASS: the ON arm sits 0.42% below NInfer for BF16 and 0.38% below for FP8.
Receipts are in `evidence/batched-flags-20261021/followup/`.

## Prefill isolation (each flag alone vs all off)

Setup: BF16 KV, MTP4, 8K prompt (`pg19-8k`), 2 output tokens, 7 repetitions in alternating
order, measured on the `ebb488ba0` bundle. Receipts are in `evidence/batched-flags-20261021/isolation/`.

| Flag alone | On median ms | Off median ms | Median ratio | 95% CI |
| --- | --- | --- | --- | --- |
| MTP_SESSION_REUSE | 639.37 | 636.28 | 1.0055 | [1.0038, 1.0062] |
| VERIFY_ATTENTION_MMA | 636.25 | 636.28 | 0.9997 | [0.9990, 1.0007] |
| VERIFY_DOWN_ADD | 636.51 | 636.28 | 1.0004 | [0.9995, 1.0008] |
| VERIFY_FP8_SWIGLU | 636.13 | 636.28 | 1.0003 | [0.9995, 1.0008] |

Six pairs are counted, not seven. OFF repetition 6 aborted before running because the
artifact pin check reported "native source SHA256 differs from pinned artifact". A re-hash
of `/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer` straight afterward matched the pin
(`74d2c571...`, 23,719,715,844 bytes, unmodified since 2026-09-19). That points to a
transient read error, not corruption. The other 34 runs hashed the same file cleanly.

Attribution: the whole batched prefill delta (+0.2..0.7%) comes from `MTP_SESSION_REUSE`.
The three epilogue and MMA flags are neutral, with every CI spanning 1.0. Each reuse-arm
receipt reports `reused_requests: 5` (the warmups), so the timed prefill runs on a retained
arena.

Mechanism: the timed span is identical on both paths. It runs `synchronize`, starts the
timer, then forwards the chunks. Only the state the forward meets differs. A fresh session
allocates and zero-uploads its 2.8 GB arena right before the timer starts. A reused session
instead resets 154 MB of recurrent state and keeps the previous request's KV, stream regions
and prompt-hidden buffer. The extra 3 ms is a residency effect (L2, TLB and allocator page
state); there is no added work.

Decision: accept it as a trade-off and keep the flag. Reuse adds about 3 ms of prefill at 8K,
but it removes the per-request target and draft session construction that lane L1 measured
at about 125 ms. In the batched run, with every flag on, full request improves in all six MTP4
cells. That run cannot say how much of the gain is reuse's own; this isolation timed prefill
only. The flag stays default-off and opt-in. A follow-up could zero-touch the retained KV before the timer
to see whether that recovers the 3 ms, but no change is made here.

## Matched NInfer comparison

PENDING.

kb: this entry.
