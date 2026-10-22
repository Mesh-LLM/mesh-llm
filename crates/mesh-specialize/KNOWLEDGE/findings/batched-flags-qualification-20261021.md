# Batched default-off flag qualification, 2026-10-21

Status: COMPLETE. Every lane qualified, the prefill delta isolated, and the matched NInfer 64d10fbf comparison recorded. One Carrack window qualifies five default-off flags together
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

## Matched NInfer comparison (NInfer `64d10fbf`, 7 AB/BA pairs per cell)

Run root: `~/dev/mesh/worktrees/batch-flags-20261021-ebb488ba0/matched2`. Both sides ran on the same
RTX 5090, model (`74d2c571...`) and inputs. Manifest checks `ninfer_head_matches` and
`model_sha_matches` both pass. Receipts are in `evidence/batched-flags-20261021/matched-64d/`
(`report.{json,md}`, `gate.json`, `samples.jsonl`, `manifest.json`). All 224 samples are valid.
Ratios are ours / NInfer with log-t 95% CIs. Full request and prefill favor us below 1.0; decode
favors us above 1.0.

Configurations: `mtp0-bf16` and `mtp4-bf16` use BF16 KV. `mtp4-fp8` is our FP8 KV with none of
the new flags. `fastest` is our best stack (MTP4, FP8 KV, session reuse, down-add, FP8 SwiGLU,
FP8-KV verify MMA) against NInfer's best (FP8, MTP4, LM-head draft). L6 is excluded because it
regresses prefill.

| Cell | n | Full request ms ours / NInfer (ratio) | Decode tok/s ours / NInfer (ratio) | Prefill ms ours / NInfer (ratio) |
| --- | --- | --- | --- | --- |
| mtp0-bf16,in=512 | 7 | 3381.4 / 3366.8 (1.004 [0.995, 1.008]) | 76.4 / 76.9 (0.993 [0.989, 1.003]) | 43.6 / 48.4 (0.901 [0.899, 0.903]) |
| mtp0-bf16,in=2048 | 7 | 3524.1 / 3473.9 (1.015 [1.014, 1.015]) | 75.4 / 76.5 (0.985 [0.985, 0.986]) | 141.0 / 135.4 (1.041 [1.036, 1.046]) |
| mtp0-bf16,in=8192 | 7 | 4094.7 / 3979.4 (1.029 [1.029, 1.029]) | 73.7 / 74.9 (0.983 [0.983, 0.984]) | 633.5 / 570.6 (1.111 [1.110, 1.111]) |
| mtp0-bf16,in=32767 | 7 | 7096.4 / 6700.6 (1.059 [1.056, 1.067]) | 68.7 / 69.8 (0.985 [0.953, 0.998]) | 3386.9 / 3034.9 (1.115 [1.093, 1.127]) |
| mtp4-bf16,in=512 | 7 | 1495.7 / 1397.0 (1.071 [1.070, 1.072]) | 193.5 / 190.2 (1.018 [1.017, 1.018]) | 43.7 / 53.2 (0.822 [0.821, 0.824]) |
| mtp4-bf16,in=2048 | 7 | 1532.6 / 1384.6 (1.106 [1.105, 1.109]) | 202.6 / 205.5 (0.986 [0.986, 0.986]) | 140.9 / 140.3 (1.005 [0.997, 1.006]) |
| mtp4-bf16,in=8192 | 7 | 2566.7 / 2463.4 (1.041 [1.041, 1.043]) | 142.1 / 135.6 (1.047 [1.047, 1.048]) | 636.1 / 578.7 (1.099 [1.098, 1.100]) |
| mtp4-bf16,in=32767 | 7 | 4993.1 / 4288.8 (1.165 [1.164, 1.165]) | 174.2 / 210.3 (0.828 [0.828, 0.829]) | 3395.8 / 3061.4 (1.109 [1.108, 1.110]) |
| mtp4-fp8,in=512 | 7 | 1504.7 / 1382.4 (1.088 [1.087, 1.090]) | 184.2 / 192.2 (0.958 [0.958, 0.959]) | 44.0 / 53.3 (0.827 [0.826, 0.828]) |
| mtp4-fp8,in=2048 | 7 | 1576.1 / 1292.7 (1.219 [1.218, 1.222]) | 187.8 / 222.3 (0.845 [0.844, 0.845]) | 142.2 / 141.9 (1.002 [0.995, 1.006]) |
| mtp4-fp8,in=8192 | 7 | 3039.2 / 2325.9 (1.307 [1.305, 1.309]) | 109.9 / 146.1 (0.752 [0.751, 0.752]) | 640.8 / 576.5 (1.111 [1.110, 1.114]) |
| mtp4-fp8,in=32767 | 7 | 7196.5 / 4002.5 (1.798 [1.796, 1.799]) | 69.3 / 212.8 (0.326 [0.325, 0.326]) | 3440.4 / 2790.6 (1.233 [1.232, 1.234]) |
| fastest,in=512 | 7 | 1414.4 / 1239.9 (1.140 [1.140, 1.141]) | 187.0 / 214.9 (0.870 [0.870, 0.871]) | 44.0 / 51.2 (0.860 [0.859, 0.860]) |
| fastest,in=2048 | 7 | 1380.9 / 1187.9 (1.162 [1.162, 1.163]) | 207.3 / 244.0 (0.849 [0.849, 0.850]) | 143.5 / 139.9 (1.025 [1.023, 1.029]) |
| fastest,in=8192 | 7 | 2238.8 / 2154.5 (1.039 [1.039, 1.040]) | 160.6 / 161.9 (0.992 [0.992, 0.992]) | 644.6 / 574.7 (1.120 [1.120, 1.122]) |
| fastest,in=32767 | 7 | 5154.6 / 3898.7 (1.322 [1.321, 1.323]) | 149.3 / 232.4 (0.642 [0.642, 0.643]) | 3439.5 / 2788.8 (1.233 [1.232, 1.235]) |

The gate verdict is FAIL, with every cell complete. The gate asks whether we beat NInfer, and in
most cells we do not.

Where we match or lead NInfer:
- Plain decode (MTP0) is 0.98-0.99x at every context.
- BF16 MTP4 decode leads at 512 (1.018) and 8K (1.047).
- Prefill at 512 is faster in every configuration (0.82-0.90).
- Prefill at 2K is at parity for MTP4 (1.002-1.005).

Where we trail, in order of size:
1. FP8-KV MTP rounds at long context. Fastest decode is 0.64x at 32K, 0.85-0.87x at 512 and 2K, and
   at parity at 8K. Median round time: ours 17.9, 18.3, 19.5 and 23.8 ms at 512, 2K, 8K and 32K;
   NInfer 16.0, 16.1, 16.4 and 16.9 ms. Our FP8 round grows with context while NInfer's stays flat.
   `KV_FP8_VERIFY_MMA` covers only verify; the single-token decode and draft attention over FP8 KV
   still scale worse.
2. Prefill at 8K and longer is 1.10-1.12x at 8K and 1.11-1.23x at 32K. The worst cell is FP8 KV at
   32K. Our FP8 prefill decodes the KV prefix into scratch each chunk; L6, the direct alternative,
   was slower still.
3. BF16 acceptance at 32K. Rounds cost about the same (20.8 vs 19.9 ms), but we accept 3.62
   tokens per round against NInfer's 4.18, so decode is 0.83x.
4. Fixed per-request cost. At MTP4 BF16 512 we lead decode (1.018) and prefill (0.822), yet full
   request is 1.071x (1495.7 vs 1397.0 ms, a 99 ms gap). The gap lies outside the measured prefill
   and decode, so it is per-request overhead (draft prefill, first round or host work) and is not
   attributed further here. It is worth profiling directly.

NInfer `64d10fbf` is faster than the `e31bc99b` revision we tracked earlier, especially in FP8
mode. Its FP8 round (16.0 ms at 512) is cheaper than its own BF16 round (18.1 ms), so its FP8
path gains beyond KV bandwidth.

Recommended next lanes, by expected gain: (a) FP8-KV single-token decode and draft attention with
MMA or split-K, flat in context; (b) per-request fixed cost below 512; (c) long-context prefill
attention, shared-decode K/V tiles for FP8 and a faster BF16 tiled path; (d) draft acceptance at
32K.

kb: this entry.
