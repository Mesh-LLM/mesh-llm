# Remaining speed gaps vs NInfer and the plan to close them (2026-11-30)

Lead synthesis of `FRESH-ATTRIBUTION.md` (note removed 2026-12-02; result recorded here) (reviewed PASS), `PREFILL-ELEMENTWISE.md` (note removed 2026-12-02; result recorded here), `DRAFT-KV-MMA.md` (note removed 2026-12-02; result recorded here), `FP8-KV-ACCEPT.md`, `E2E-FRESH.md`. Workload: 8,192-token prompt, MTP4, 256 greedy tokens, frozen product vs NInfer pin on Carrack's RTX 5090.

## 1. What is actually behind

Two deficits are engine work on identical input, so they do not depend on which tokens get generated:

| Deficit | BF16 KV | FP8 KV |
| --- | ---: | ---: |
| Prefill kernel time, 8,192 tokens | +30.8 ms (609.1 vs 578.3, +5.3%) | +32.4 ms (608.8 vs 576.4, +5.6%) |
| Decode round wall time | +0.166 ms (16.784 vs 16.618, +1.0%) | +0.348 ms (16.736 vs 16.388, +2.1%) |
| of which GPU kernel time (union) | +0.305 ms | +0.403 ms |
| of which non-kernel time (we lead) | -0.139 ms | -0.055 ms |

At equal acceptance that is about 46 ms (BF16) and 60 ms (FP8) per 8K+256 request: 2 to 3%.

Acceptance is NOT established either way. Every acceptance and request-time number so far comes from one prompt, and the engines (and our own FP8 arms) emit different tokens within the first 20 positions, so each arm is drafting a different text. Observed acceptance spans 46.6 to 54.7% across five arms while mean NLL moved 0.06%. One round is about 16.5 ms, so two rounds of trajectory luck is the whole BF16 "lead". Treat the BF16 request lead and the FP8 scale-rounding gain as single-prompt results until the multi-prompt suite (section 3, step 0) confirms them.

## 2. Where the time goes

### Prefill (ms per request, ours minus NInfer)

| Group | BF16 | FP8 | Note |
| --- | ---: | ---: | --- |
| Norm / quantize / elementwise block | +9.83 | +11.00 | ten small kernels, table below |
| NVFP4 down + residual | +6.46 | +6.05 | 224 launches, 319 vs 290 us (9.9% BF16, 9.2% FP8); two earlier ports spilled or were neutral |
| Draft K/V + surrounding launches | +4.49 | +4.55 | 6.0 vs 1.5 ms; 8 K/V launches vs 4 |
| Attention main (+ FP8 merge) | +3.00 | +4.13 | 4% per launch BF16, 5.1% FP8 |
| FP8 projection (main minus reduction) | +2.51 | +2.38 | 608 vs 544 launches |
| FP8 SwiGLU | +2.37 | +2.35 | 32 launches, 7% per launch |
| NVFP4 gate/up/SwiGLU | +2.28 | +1.95 | 1.8% per launch BF16, 1.5% FP8 |
| GDN (prepare +1.45, convolution -1.70, rest) | -0.03 | +0.02 | even overall |

Elementwise block by function (ms per request, from the per-kernel traces):

| Function | Ours | NInfer | BF16 gap | FP8 gap |
| --- | --- | --- | ---: | ---: |
| RMS norm + NVFP4 quantize, width 5120 | `prefill_fused_quant_packed` 224 x 27.4 us | `rmsnorm_cta_bf16x2` 10.1 + `nvfp4_a4_quantize` 6.8 us | +2.36 | +2.29 |
| GDN gated RMS norm | `gdn_gated_rms_norm_ninfer` 192 x 24.8 us (grid 24576 x 128) | `rmsnorm_d128_bf16x2` 17.2 us (grid 12288 x 256) | +1.45 | +1.42 |
| Residual add on FP8-MLP layers | `residual_add_bf16` 32 x 44.2 us | none (folded elsewhere) | +1.41 | +1.42 |
| FP8 row quantize, width 6144/17408 | `fp8_quantize_bf16_rows` 288 x 14.3 us, 125 registers | `fp8_a8_quantize` 6.6 us (and 34.6 us x 32) | +1.32 | +1.34 |
| Attention Q/K norm + RoPE | `attention_prep_qk_fused` 64 x 46.8 us | two `rmsnorm_warp` + `rope_fixed` = 27.0 us | +1.27 | +1.43 |
| RMS norm + FP8 quantize, width 5120 | `prefill_fused_quant` 288 x 18.7 us | 10.1 + 5.9 us | +0.79 | +0.78 |
| NVFP4 quantize, width 17408 | `nvfp4_quantize_ninfer_packed` 29.8 us | 26.7 us | +0.68 | +0.65 |
| KV cache write | `attention_kv_append` 9.5 us (FP8: two kernels, 26.4 us) | `write_bf16` 5.2 us (`write_fp8` 5.5 us) | +0.27 | +1.34 |
| Attention output gate | `attention_gate_fused` 20.7 us | `sigmoid_mul_bf16x8` 17.2 us | +0.23 | +0.28 |
| Embedding gather | 24.7 us x 4 | 11.8 us x 4 | +0.05 | +0.05 |

Key reading: our FUSED kernels are slower than NInfer's two SEPARATE launches doing the same work (27.4 vs 16.8 us; 18.7 vs 16.0 us). The rejected first attempt polished the fused kernel's FP8 epilogue; the loss is in the kernel body. Fusion is not buying anything here.

### Decode round (ms per round, GPU kernel time, ours minus NInfer)

| Group | BF16 | FP8 | Largest rows |
| --- | ---: | ---: | --- |
| MLP | +0.207 | +0.181 | NVFP4 gate/up +0.107 (3.0% BF16, 2.7% FP8), NVFP4 down +0.055 (2.6%), norm+quantize net +0.034 |
| MTP draft | +0.151 | +0.209 | small norm/residual/SwiGLU and embedding/concat kernels +0.077 (2.6 vs 1.05 us per launch); projections +0.061 BF16 / +0.065 FP8; FP8 draft attention partial +0.042 (0.099 vs 0.057) |
| GDN | +0.038 | +0.056 | QK prepare +0.062 (NInfer has no such launch), recurrence +0.056; we lead on convolution and output projection |
| Attention | +0.011 | +0.075 | FP8 partial/append +0.057, QK norm / KV write +0.030 |
| Target bookkeeping | +0.031 | +0.031 | sampling/accept 10 launches vs 3, entry embedding 2 vs 1, verify control 3 vs 1 |
| **Kernel sum** | **+0.438** | **+0.552** | |

FP8 rounds also carry 0.086 ms more non-kernel time than our own BF16 rounds (0.246 vs 0.160), part of it extra copy/memset activity (+0.024). That is a host-side FP8 cost with no kernel behind it.

## 3. Plan

Gate change (decision): a port that adopts NInfer's arithmetic no longer has to be bitwise-identical to our current kernel. It must (a) match the NInfer arithmetic it claims, on a witness, (b) pass the NLL quality gates (`compare_scores.py`: overall, per-domain, >2-nat tail), and (c) win on the multi-prompt suite. The FP8 KV scale change is the precedent. Draft-only changes cannot alter target logits; they gate on acceptance and speed. Ports that keep our arithmetic stay bitwise-gated. Every kept change still needs no spill, clean sanitizers, cargo check and clippy.

| Step | What | Expected | Gate |
| ---: | --- | --- | --- |
| 0 | Multi-prompt paired suite (8 to 12 prompts, both KV modes, ours / ours+FP8 scale / NInfer) and reusable runner | makes acceptance and request time trustworthy; decides whether FP8 scale rounding is a real gain | review recomputes from raw |
| 1 | Port map: for each kernel above, NInfer source vs ours, exact arithmetic differences, port size | implementation specs | review spot-checks citations |
| 2 | Prefill elementwise: replace the fused norm+quantize kernels and the eight others with NInfer's shapes, largest first | up to -9.8 / -11.0 ms prefill | per above |
| 3 | Draft K/V: pair MMA with the FC schedule (same arithmetic our draft FC already uses), fold surrounding launches | up to -4.5 ms prefill; also trims draft projections per round | acceptance on suite + speed |
| 4 | BF16 prompt attention without the per-block V convert (`MESH_SPECIALIZE_KV_V_FP16`, already in tree); FP8 split-loop promotion for long prompts | about -8 ms BF16 prefill (kernel measured 0.86 to 0.92x at other lengths; 8K unmeasured); -1.8 ms FP8 | GPU checks and sanitizers never run for it; quality gate |
| 5 | Decode small kernels: MTP elementwise launches, target bookkeeping launches (merge 10+2+3 into NInfer's 3+1+1), MLP norm, GDN QK-prepare fold | up to -0.18 ms/round = BF16 round parity | bitwise where arithmetic is unchanged |
| 6 | FP8 decode: draft and target attention partial, KV write, and the 0.086 ms FP8 host gap | up to -0.21 ms/round on FP8 | as step 2 |
| 7 | FP8 SwiGLU (one kernel shape, 7%) and FP8 projection launch count | up to -4.9 ms prefill | as step 2 |
| 8 | NVFP4 down: fresh ncu limiter study on the current build before any code; retry only if it shows a different limiter than the spill | up to -6.5 ms prefill, +0.055 ms/round | study first |

Budget: steps 2 to 4 recover about 22 ms (BF16) or 18 ms (FP8) of the 31 to 32 ms prefill gap; steps 7 and 8 are needed to reach parity on TTFT. Steps 5 and 6 reach round parity without touching the big NVFP4 kernels, which are within 3% and already heavily tuned. Beating NInfer on TTFT needs nearly every prefill step to land; beating it on round time and request time is the more likely outcome.

Not in the plan: fused draft prefill (measured, moves work, 1 to 2 ms), timing-only first-token reorder (unfair), warp-specialized NVFP4 retries without new evidence.

## 4. Upstream NInfer refresh (2026-11-30)

Sources: `NINFER-REFRESH.md` (note removed 2026-12-02; result recorded here), `NINFER-UPSTREAM-CHANGES.md` (note removed 2026-12-02; result recorded here), `REVIEW-NINFER-REFRESH.md` (note removed 2026-12-02; result recorded here) (timing table recomputed from 42 raw receipts, PASS).

- The benchmark pin is NInfer `2c94555b8a74` (2026-10-23). `0daf4c09be` is a MeshLLM product commit label. Upstream head is `22c225b6` (2026-11-29), 349 commits ahead, built in isolation under `carrack:/home/ndizazzo/ninfer-speed-20261130/ninfer-latest/`. The existing model artifact loads unchanged.
- CORRECTED by section 7: head is slower than the pin on TTFT (+4.1 ms BF16 / +2.4 ms FP8 across 13 prompts) but FASTER per round (-0.121 / -0.100 ms paired median; -0.09 to -0.14 ms on the three prompts with identical tokens; only p11 also has identical draft counts, -0.093 ms). Head is slower per round on two BF16 prompts, p00 and p03. Round time is trajectory-dependent.
- Head changed arithmetic: its tokens diverge from the pin at index 14 (BF16) and 18 (FP8). Its FP8 KV cache is a new format (`824bd3a4`: E4M3FN, groups of 128, UE8M0 scales). On prompt 0 that format gave 42.9% acceptance against the pin's 53.2% (94 vs 82 rounds, +205 ms per request). One prompt; rerun on the suite before concluding.
- Adaptations worth taking from head, mapped to section 3: (1) batch greedy/accept across verify rows, `afeab9fc`, step 5, copy only the batching, not the selector; (2) stage five-row GDN record inputs, `0d32c2a6`, step 5; (3) quantize/weight-load overlap, `bc72f853`, steps 2/8, only if a timeline shows overlap; (4) small graph patches, `cbd9cded` `2d26188b` `73db35ee`, steps 5/6; (5) distinct draft and verify extents, `2492b0d2` `b846f087` `e1852c20`; (6) narrower warp shapes for GDN control, `3fb2bd62`; (7) head's FP8 codec as a separate arm, last.
- WITHDRAWN for round time (section 7): the "suspected regressions" `65148de2` (GDN commit-fold rework) and `afeab9fc` (verify/proposal selector) were named from the prompt-0 outlier. Head is faster per round on identical tokens (and on identical draft counts on p11), so these are now candidates to study, not to avoid. The TTFT regression (+4 ms prefill) stands.

## 5. Suite result (13 prompts, 2026-11-30)

Source: `carrack:/home/ndizazzo/ninfer-speed-20261130/suite/frozen-20261130/results.md` (replay byte-identical). Frozen build vs NInfer pin, one run per prompt and arm.

- Acceptance is a wash between engines: ours minus pin is median +0.63 pp / mean +2.70 pp on BF16 (range -5.7 to +28.5) and median -0.62 / mean +0.65 pp on FP8.
- Request time: ours is slower by a median 36.6 ms on BF16 (faster on 5 of 13 prompts) and 53.5 ms on FP8 (faster on 4 of 13). That is the two fixed deficits: TTFT +32.0 ms (range +30.7 to +36.1) and round time +0.096 ms (BF16) / +0.265 ms (FP8) over about 73 rounds.
- FP8 KV scale rounding does NOT raise acceptance across prompts: mean +0.01 pp, median +0.59 pp, 8 prompts up, 4 down, 1 tied (prompt 7 lost 19.9 pp, prompt 8 gained 18.3 pp). Request time: median -1.3 ms, mean +8.2 ms. Prompt 0's +7.9 pp and -150 ms were trajectory luck. Decision: take it back out of the default once the ports wave finishes (diff preserved at `carrack:.../e2e-1/candidate.patch`); it is not a speed change.
- Consequence: single-prompt acceptance or request numbers must not be used to judge a change. Bitwise-exact changes are judged on prefill ms and round ms; numerics changes on the suite.
- To lead on request time at this workload we need about -37 ms (BF16) and -54 ms (FP8).

## 6. Wave 1 ports: results and what they change (2026-11-30)

Sources: `PORTS-1-GDN-NORM.md` (note removed 2026-12-02; result recorded here), `PORTS-1-MTP-SMALL.md` (note removed 2026-12-02; result recorded here), `REVIEW-PORTS-1.md` (note removed 2026-12-02; result recorded here) (both notes PASS), and the lead's reduction of `carrack:.../ports-1/split-norm-quant/row1/ab`.

| Port (our arithmetic kept, bitwise-exact) | Projected | Measured | State |
| --- | ---: | ---: | --- |
| GDN gated norm, NInfer's 12288 x 256 layout | -1.45 ms prefill | -0.027 ms by trace (24.767 -> 24.629 us per launch); paired prefill -0.23 / -0.45 ms, inside noise | kept, negligible |
| Exact split of fused norm + NVFP4 quantize (row 1) | -2.36 ms prefill | +1.40 ms BF16 (0 of 7 pairs faster), +1.54 ms FP8 (1 of 7) | rejected, never applied to the worktree |
| Exact split of fused norm + FP8 quantize (row 6) | -0.79 ms prefill | +0.28 ms BF16 (2 of 7 pairs faster), +0.51 ms FP8 (1 of 7) | rejected, never applied to the worktree |
| Draft small launches (copies, split, residual, SwiGLU layout) | -0.077 ms/round | -0.020 ms/round BF16, -0.006 FP8 (6 of 7 pairs each) | kept, small |

Net of wave 1 across 13 prompts against the frozen build (`WAVE1-CLOSEOUT.md` (note removed 2026-12-02; result recorded here)): tokens identical on all 26 (prompt, KV) pairs; round -0.017 ms (BF16) and -0.028 ms (FP8); request -0.8 and -2.3 ms; prefill unchanged. The one slow run (p09 BF16, +0.121 ms per round) did not reproduce: a five-pair rerun has wave 1 faster in 5 of 5, -0.016 ms per round.

Reading: copying NInfer's launch geometry while keeping our instructions buys almost nothing, and our separate norm and quantizer kernels are slower than our own fused kernel. NInfer's per-launch advantage in these kernels is in the kernel bodies (reduction scheme, lane-0 rsqrt broadcast, reciprocal multiply, vector loads, single rounding), not in grid shape or fusion boundaries.

Method change for the elementwise block (step 2):
1. Stop geometry-only ports.
2. Per kernel, compile the pin's kernel with nvcc as a TEST-ONLY reference (not shipped), run it next to ours in the existing trial harness (`src/kernels/cuda/*_trial.rs`) on identical buffers, and record us per launch and the bitwise output difference. That gives the real in-process target and removes the 30-minute end-to-end A/B from the inner loop.
3. Port the body until our launch matches the reference, then integrate and judge on the suite plus NLL gates.

Order for wave 2: (a) prefill chunk-size sweep on both engines (no code); (b) draft K/V pair projection under the relaxed gate (-3.4 to -4.5 ms prefill; draft-only numerics); (c) BF16 attention without the V convert, `MESH_SPECIALIZE_KV_V_FP16` (about -8 ms BF16 prefill, unmeasured at 8K); (d) reference-oracle ports for rows 1 and 4.

Sequencing rule: one code lane at a time, started by the lead only after the previous lane's report is verified. Lanes keep ending before their Carrack campaigns finish, which let a dependent lane start on an unjudged change.

## 7. Targets after the latest-NInfer suite (13 prompts, 2026-11-30)

Source: `SUITE-NINFER-LATEST.md` (note removed 2026-12-02; result recorded here) (26 runs, replay byte-identical, lead addendum on matched prompts).

FP8 columns use ours-base-fp8 (the frozen default), not the scale-rounding arm.

| Ours frozen minus | BF16 request (median / mean) | Ours faster | BF16 TTFT | BF16 round | FP8 request (median / mean) | Ours faster | FP8 TTFT | FP8 round |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NInfer pin `2c94555b` | +36.6 / +5.3 ms | 5 of 13 | +32.0 ms | +0.096 ms | +53.5 / +64.4 ms | 4 of 13 | +31.6 ms | +0.265 ms |
| NInfer head `22c225b6` | +74.8 / +68.7 ms | 2 of 13 | +27.9 ms | +0.223 ms | +9.2 / +6.9 ms | 5 of 13 | +29.4 ms | +0.347 ms |

- Head against pin: BF16 request -6.1 ms median / -63.4 ms mean (head faster on 9 of 13); FP8 request +58.1 / +57.4 ms (head slower on 10 of 13; its new group-128 FP8 cache costs -2.7 pp median acceptance and +4 rounds).
- Hardest target per mode: BF16 = head (mean request 1783.9 ms vs pin 1847.3, ours 1852.6); FP8 = pin (1770.2 ms vs head 1827.6, ours 1834.5).
- To lead both NInfer versions we need about -70 to -75 ms per request on BF16 (against head) and -55 to -65 ms on FP8 (against the pin). On BF16 against head that is the whole TTFT gap (28 ms) plus 0.22 to 0.27 ms per round (16 to 20 ms over 73 rounds) plus about one round of acceptance. Wave 1 delivered about 0.02 ms per round and no measurable prefill. The round target is now more than parity with the pin.
- Next measurement: three-engine nsys attribution on prompt 9 (BF16), the one prompt where ours, pin and head generate identical tokens, to see per role where head gained 0.14 ms per round over the pin and where we lose 0.27 ms to head. Head drafts 278 tokens there against 283 for the pin and ours, so the attribution has to separate narrower drafts from faster kernels. That replaces the prompt-0 attribution (85 vs 90 rounds, different work) as the decode reference and decides which upstream adaptations (section 4) are worth porting.

## 8. Matched-token attribution and wave 2 order (2026-11-30)

Sources: `MATCHED-ATTRIBUTION.md` (note removed 2026-12-02; result recorded here) (reviewed: every recomputed number matches, all 41 decode and 17 prefill roles), `ADAPTATIONS.md` (note removed 2026-12-02; result recorded here), `REVIEW-MATCHED.md` (note removed 2026-12-02; result recorded here). Prompt p09, BF16 KV: ours frozen, pin and head generate the same 256 tokens in 71 rounds (head drafts 278 tokens, pin and ours 283). Five alternating repetitions per engine.

| Metric (ms) | Ours | Pin | Head | Head - pin | Ours - pin | Ours - head |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TTFT | 594.217 | 561.821 | 566.197 | +4.114 | +32.319 | +28.363 |
| Prefill | 580.446 | 561.015 | 565.839 | +4.641 | +19.431 | +14.951 |
| Round | 16.694 | 16.575 | 16.448 | -0.126 | +0.119 | +0.247 |
| Request | 1782.869 | 1739.319 | 1734.216 | -5.178 | +43.980 | +48.989 |

Head is 0.126 ms per round faster than the pin by wall time and 0.069 ms by kernel time. The kernel-time components (ms per round): GDN recurrence -0.061 (`recurrent_record_kernel` 6.94 us replaced by `record_window_kernel` 5.66 us, same grid and launch count, commit `0d32c2a6`); five fewer draft steps -0.038 and one fewer execution -0.008 (adaptive proposal depth, `e1852c20`); NVFP4 gate/up -0.027; its proposal kernels are 0.047 slower at equal width. Head lost prefill time in NVFP4 gate/up (+2.79 ms), FP8 projection (+1.85) and NVFP4 down (+0.85).

Decode, ours minus head, ms per round (kernel sum +0.427, union +0.316, wall +0.238; our non-kernel time is 0.12 lower):

| Role | Ours | Head | Gap | Note |
| --- | ---: | ---: | ---: | --- |
| GDN recurrence + GDN QK prepare (see section 11: net of the fold role the gap is +0.116) | 0.448 | 0.272 | +0.176 | ours 8.04 us record (`gdn_recurrent_ninfer_record_v2`, `kernels/nvptx/gdn_verify_v2.rs:170`) plus a separate 1.28 us prepare launch; head 5.66 us with normalization inside |
| MLP NVFP4 gate/up/SwiGLU | 3.682 | 3.546 | +0.136 | 65.7 vs 63.3 us per launch; decode kernel is `nvfp4_swiglu_small_t_w8s2_ninfer_silu` |
| MTP projections and proposal head | 1.918 | 1.816 | +0.102 | 1 to 8% slower per launch |
| MTP small ops | 0.122 | 0.060 | +0.062 | wave 1 already took about 0.02 of this |
| NVFP4 down/residual | 2.133 | 2.082 | +0.051 | `nvfp4_verify_down_add_v2` |
| MLP norm, net of NInfer's separate quantize | 0.192 | 0.158 | +0.034 | |
| Attention partial / append | 0.498 | 0.464 | +0.034 | |
| Target sampling, entry norm | 0.036 | 0.008 | +0.028 | 12 launches vs 4 |

Prefill, ours minus head, ms per request: elementwise block about +10 (the +16.2 "Other" row net of norms and quantize), NVFP4 down +5.65, draft K/V +3.40 and surrounding +1.02, attention main +3.13, FP8 SwiGLU +2.16, GDN prepare +1.31, FP8 projection +1.20. We lead head on NVFP4 gate/up prefill by 0.31.

Wave 2 order (one code lane at a time):
1. GDN recurrence: (a) head-style staged record windows in our v2 record kernel, arithmetic unchanged; (b) fold the separate QK prepare launch into it. Up to 0.176 ms per round, about 12.5 ms per request.
2. Draft K/V pair projection, relaxed gate: -3.4 to -4.4 ms prefill.
3. Fixed three-step draft route experiment (head's adaptive depth): up to -0.038 ms per round; changes acceptance, judged on the suite.
4. Prefill elementwise kernels against test-only NInfer references: up to -10 ms.
5. BF16 attention without the V convert: up to -3.1 ms against head's attention main.
6. MLP norm, target sampling batching, entry norm: about -0.06 ms per round.
7. NVFP4 gate/up and down (decode +0.19 ms per round; prefill +5.65 ms in down alone, +5.34 ms with gate/up, where we lead by 0.31): ncu study before any code.

Budget against head on p09: 49 ms to lead. Items 1 to 6 sum to about 36 to 37 ms if every one lands at its bound; the NVFP4 kernels (item 7, about 19 ms) are needed too. Nothing here is additive by guarantee.

## 9. Chunk-size sweep (2026-11-30)

Source: `CHUNK-SWEEP.md` (note removed 2026-12-02; result recorded here) (lead reduction of 60 runs; reviewed, all cells reproduce). 2,048 rows is our default, our maximum and our fastest setting. The NInfer pin's best is 4,096 on BF16 (4.3 ms faster than 2,048) and 2,048 on FP8, so the TTFT gap to close is +36 to +37 ms (BF16) and +32 to +33 ms (FP8) best against best. NInfer's own default (a fixed 1,024 rows for this model, `src/models/qwen3_5/startup.cpp:45-47`; receipts show 8 prefill units) is 17 to 26 ms slower than its 2,048 setting, so default against default our TTFT gap is 6 ms (BF16) and 15 ms (FP8). No chunk-size change is planned for us.

## 10. Wave 2, GDN recurrence: rejected (2026-12-01)

Sources: `PORTS-2-GDN-RECURRENCE.md` (note removed 2026-12-02; result recorded here); lead recomputation of both A/Bs from `carrack:/home/ndizazzo/ninfer-speed-20261130/ports-2/gdn-recurrence/{a,b}/ab` (28 runs each). Prompt p09, 7 alternating pairs per KV mode, both arms from one executable and PTX, tokens and rounds identical in every pair. Bitwise witness, zero spill and all four sanitizers passed for both steps.

| Step | BF16 round | FP8 round | Per launch | State |
| --- | ---: | ---: | --- | --- |
| A, head-style staged record windows (arithmetic kept) | +0.038 ms (0 of 7 faster) | +0.051 ms (0 of 7) | 8.08 us -> 9.10 us | reverted |
| B, QK prepare folded into the record kernel | +0.025 ms (0 of 7) | +0.025 ms (1 of 7) | record + prepare 9.37 us -> 9.76 us | reverted |

The worktree is back at the wave 1 state (`4b7288a10` plus the GDN gated-norm and draft small-op patches); the rejected patches are on Carrack as `ab-staging.patch` and `candidate.patch`.

Reading: this is the fourth structure-only port that failed to recover NInfer's speed (GDN norm layout, two fused-kernel splits, record staging and fold). Head's record kernel stages raw BF16 K, Q and V and normalizes inside; ours stages FP32 K and Q planes produced by a separate launch, which is twice the bytes. The memory schedule does not transfer without the representation. Structure-only ports are finished as a method. What remains is adopting NInfer's representation or arithmetic kernel by kernel, each judged on NLL quality and the 13-prompt suite.

## 11. GDN representation spec: reviewed, deprioritized (2026-12-01)

Sources: `GDN-REPRESENTATION-SPEC.md` (note removed 2026-12-02; result recorded here), `REVIEW-GDN-SPEC.md` (note removed 2026-12-02; result recorded here) (34 PASS, 4 FAIL: code facts and arithmetic right; three causal claims about the speed gap unsupported; consumer list incomplete).

- CORRECTION to section 8: the "+0.176 ms per round" GDN gap counted record and QK prepare only. NInfer's cheaper record kernel defers state publication to its fold, which costs it more than ours every round (pin 0.167, head about 0.158, ours 0.098 ms per round). Over prepare + record + fold, ours minus pin is +0.045 ms per round (0.546 vs 0.501) and ours minus head about +0.116. Item 1's bound is 0.116 ms per round (about 8 ms per request), not 0.176.
- Our separate QK prepare launch (0.062 ms per round) is larger than the whole net gap to the pin, so removing it is the part the trace supports. The exact fold already tried (section 10, step B) was slower. The untested variant is the spec's: read raw BF16 Q and K and normalize in registers with the pin's formula, keeping our FP32 state and publication. That changes target logits, so it needs the NLL gates and the suite, and touches the record consumers the review lists (recovery capture, layer-00 diagnostics, verify-check expectations).
- Decision: not next. It is an L-sized change to target numerics for at most 8 ms per request, with no ablation showing which difference carries the speed. Revisit after the draft K/V port is judged.

## 12. Wave 2, draft K/V paired MMA: kept, now the default (2026-12-01)

Sources: `PORTS-2-DRAFT-KV.md` (note removed 2026-12-02; result recorded here), `REVIEW-DRAFT-KV.md` (note removed 2026-12-02; result recorded here) (every claim PASS; suite and p09 tables recomputed from the 84 raw receipts with an independent reducer), lead recomputation of the p09 A/B and of the default-flip confirmation runs.

- One paired launch per chunk with the draft FC MMA schedule and NInfer's arithmetic; the concat is folded into the FC loads. K/V kernel time 4.61 ms (8 x 577 us) -> 1.14 ms (4 x 286 us); NInfer pin 1.22 ms. Draft prefill 11.1 -> 7.4 ms.
- 13-prompt suite, on minus off, one executable and PTX: BF16 TTFT -3.20 ms (12 of 13; the one loss, p03, is +10 ms of target prefill, which the change does not touch), acceptance +0.00 pp, request -1.85 ms; FP8 TTFT -4.28 ms (13 of 13), acceptance -0.06 pp, request -4.44 ms. Output tokens identical on 26 of 26 pairs. Decode-time dispatch unchanged.
- `MESH_SPECIALIZE_MTP_Q8_KV_PREFILL`: unset or `mma` = new path, `window` = old path. Confirmed on the flipped build (unset 7.5 ms, window 11.4 ms draft prefill, tokens equal to the suite's on arm). Those confirmation runs were profiled, so the flipped build has no unprofiled timing of its own yet.
- Cumulative worktree: `4b7288a10` + GDN gated-norm layout + draft small ops + draft K/V (`carrack:.../ports-2/draft-kv/default/cumulative.patch`).

What worked was porting a schedule we already run (the draft FC) with NInfer's arithmetic. Next in the same spirit: qualify the FP16-V prompt attention path that is already in the tree (`MESH_SPECIALIZE_KV_V_FP16`, default off, GPU checks never run), then the FP8 split-loop opt-in by prompt length, then NInfer-arithmetic ports of the prefill norm and quantize kernels.

## 13. FP16-V cache: committed strict mode cannot serve real prompts (2026-12-01)

Sources: `PORTS-2-KV-V-FP16.md`; lead check of the raw receipts under `carrack:/home/ndizazzo/ninfer-speed-20261130/ports-2/kv-v-fp16`.

- Committed `MESH_SPECIALIZE_KV_V_FP16=on` passes its synthetic exact check, zero spill, memcheck, initcheck and synccheck, then refuses every real BF16 request before committing the forward: 150 to 199 appended V values per 8,192-token prompt are not exact in FP16 (13 of 13 suite prompts; 0 of 13 on-arm runs completed, 13 of 13 off-arm runs completed). No tokens, so no A/B. It stays off.
- Upside seen before the refusal: the no-convert prompt kernel ran 365.4 us against 397.6 us on the first-chunk launch (p09 trace), about 8% faster. Decode with FP16 V is unmeasured.
- The main worktree's uncommitted diff adds a `round` mode that accepts subnormal loss and rejects overflow and NaN. It is not exact for decode and verify readers, so it needs the NLL gates, then the suite. Being qualified in a scratch build (base `4b7288a10` + draft K/V cumulative patch + that diff); neither worktree is modified.
- Open, low severity: compute-sanitizer racecheck crashed on every run and reported single cp.async hazards on the FP16-V prompt kernel and, in a control, on the production `off` prompt kernel too. The lane reads this as a tool artifact (different PCs per run, addresses the slot mapping cannot produce, zero mismatches in the exact check); every campaign so far has produced one deterministic output per engine and prompt. Not independently reviewed.

## 14. FP8 split loop blocked on racecheck; lead-run stages (2026-12-01)

- `PORTS-2-FP8-SPLITLOOP.md` (note removed 2026-12-02; result recorded here): on the current tree the split-loop producer is still byte-exact (28 of 28), zero spill, clean under memcheck, initcheck and synccheck. Racecheck reported one hazard in it in an 8,040-second run (read +0x3730 against write +0x46b0; the unsplit producer in the same run was clean), so the lane did not promote it or time it. The FP16-V lane saw racecheck crash and report isolated hazards on the production BF16 prompt kernel too. A triage lane is deciding whether these are real (`RACECHECK-TRIAGE.md` (note removed 2026-12-02; result recorded here)). The timing sweep (2K, 4K, 8K, 16K; 7 pairs each) is being run by the lead from the lane's script, so the answer on whether it wins is not held up.
- Process change: lanes keep ending before their long campaigns finish. From here a code lane writes the code, runs the short gates and leaves a staged `run.sh`; the lead runs the long stages from a detached job on Carrack; a second lane reduces and reports.
- Next code lane (ports-3): NInfer's prefill norm and activation-quantize kernels with NInfer's arithmetic, behind an off-by-default selector (port-map rows 1, 4, 6, 7; about 5.1 ms of prefill), judged on the NLL gates and the suite.

## 15. Racecheck triage: reported hazards disproved; gate tightened (2026-12-01)

Sources: `RACECHECK-TRIAGE.md` (note removed 2026-12-02; result recorded here), `REVIEW-RACECHECK-TRIAGE.md` (note removed 2026-12-02; result recorded here) (verdict upheld; ordering re-derived from the disassembly for every pair; no missed interleaving), `RACECHECK-GATE.md`.

- All six reported access pairs (one on the FP8 split-loop producer, the rest on the BF16 tiled prompt kernels including production `attention_prompt_bf16_tiled`) are tool artifacts in the current image: barriers and copy-group drains order five; the two-writer report names a byte both writers cannot reach. The tool's crashes are segfaults inside its own injected library.
- No kernel fix is indicated. The verdict covers these six pairs only.
- The 15 short clean reruns are not reproduction evidence (one split, block 0 only, zero data).
- Gate adopted: `RACECHECK-GATE.md`. The FP8 split loop needs that gate (splits > 1, generation-distinct data, three clean runs) plus sign-off on the recorded exception before it can be promoted, and only if its timing sweep shows a win.

## 16. Ports-3, prefill norm and quantize with NInfer arithmetic: no gain as built (2026-12-01)

Source: `PORTS-3-PREFILL-QUANT.md` (note removed 2026-12-02; result recorded here) (short gates; lead checked the readiness hashes and exit files on Carrack). Selector `MESH_SPECIALIZE_PREFILL_NINFER_QUANT=on`, off by default; default path unchanged.

- Correctness: both quantizers bit-identical to a CPU reference of the pin's formula (30 shape and input combinations); RMSNorm bit-identical on the GPU to the pin's own nvcc-compiled kernel in all 20 cases (82 one-step differences from a correctly rounded CPU reference, all explained by `rsqrt.approx`); zero spill; memcheck, initcheck, synccheck clean; 15 racecheck runs and 6 controls clean.
- Per launch on p09 (BF16 KV), off -> on, against NInfer:

| Role | Off | On | NInfer |
| --- | ---: | ---: | ---: |
| RMS + NVFP4 quantize, width 5120 | 27.5 us fused | 30.7 us RMS + 6.8 us quantize | 10.1 + 6.8 |
| RMS + FP8 quantize, width 5120 | 18.8 us fused | 16.7 us RMS + 6.1 us quantize | 10.1 + 5.9 |
| FP8 row quantize, width 6144 | 10.9 us | 6.9 us | 6.6 |
| FP8 row quantize, width 17408 | 41.3 us | 40.0 us | 34.6 |
| NVFP4 quantize, width 17408 | 30.0 us | 29.8 us | 26.7 |

- Prefill kernel sum 603.83 -> 604.60 ms (+0.77 ms). Unprofiled pairs: prefill +2.4 ms (BF16 KV), +0.6 ms (FP8 KV). The lead stopped the quality and speed stages; they would have measured a slower build.
- What it shows: the ported quantizers reach NInfer's per-launch times at widths 5120 and 6144. The ported RMSNorm, although bit-identical to NInfer's, takes 16.7 us (direct) and 30.7 us (with our residual sum and store) where NInfer's takes 10.1 us. So the gap in this block is not the kernel body. Candidates: our norm also carries the residual sum and store that NInfer does in its projection producer; the split materializes an intermediate plane; and something about our buffers or data flow (cache residency, alignment, in-place use).
- Next: time the pin's compiled norm kernel and ours side by side in one harness, hot and cold, to find the cause (`ELEMENTWISE-DIAGNOSIS.md` (note removed 2026-12-02; result recorded here)), and try the one piece that did win alone, the standalone FP8 row quantizer at width 6144 (about -1.0 ms).

## 17. Three results: FP16-V round mode, FP8 split loop, elementwise diagnosis (2026-12-01)

Reviewed in `REVIEW-ROUND-SPLITLOOP-DIAGNOSIS.md` (note removed 2026-12-02; result recorded here): every table in the three source notes recomputes; five points in this section were corrected from that review.

**FP16-V `round` mode (BF16 KV), scratch build with the main worktree's uncommitted diff.** Lead-run stages, lead reduction from `carrack:.../ports-2/kv-v-fp16-round`; report and review in progress.
- NLL gates: all six PASS; relative NLL change about -3e-13 overall (zero at any reported precision), no >2-nat tail.
- 13-prompt suite, round minus off, one executable and PTX: prefill -5.59 ms median (13 of 13), TTFT -5.58 ms (13 of 13), round time +0.017 ms median (slower on 13 of 13, range +0.008 to +0.074), request -4.0 ms (13 of 13), acceptance and rounds identical, output tokens identical on 13 of 13.
- It fails the round-time condition of the rule (+0.017 against a 0.005 ms allowance) and wins everything else. Break-even is about 330 rounds, roughly 1,100 generated tokens; below that it is a net gain. Decode side (`PORTS-2-KV-V-FP16-ROUND.md`, one trace pair, hypothesis): under FP16 V the decode split-attention kernel converts its staged V chunks to BF16 in shared memory before the barrier; that explains about 6.5 us of the 17 us per round. Converting in registers after the transposed load is the proposed fix, unmeasured, and by itself would not bring the round time inside the 0.005 ms allowance.

**FP8 split loop (FP8 KV).** Lead-run sweep (`PORTS-2-FP8-SPLITLOOP.md` (note removed 2026-12-02; result recorded here)): -2.45 ms at 8,192 tokens (6 of 7), -6.72 ms at 16,384 (7 of 7), not reliable at 2,048 and 4,096; tokens identical in 28 of 28 pairs. Promote for long contexts once it passes `RACECHECK-GATE.md`.

**Elementwise diagnosis** (`ELEMENTWISE-DIAGNOSIS.md` (note removed 2026-12-02; result recorded here); in-harness, 256 samples per cell; card L2 cache 96 MiB):
- Hot against cold is the big factor for every norm (pin 10.1 against 24.2 us), and it is the same for both engines, so cache residency does not explain the cross-engine gap.
- Our ported norm (`ninfer_prefill_rmsnorm`, direct, one output) with its three unused operands as runtime nulls takes 14.57 us hot; with them compiled out, 10.49 us, against the pin's 10.14 us, bit-identical output. That is one kernel. The default path's fused kernels were not null-specialized, so this is not shown to be a general cause.
- Doing the residual add inside the norm costs about 10.6 us more per launch (24.8 against 14.2 us hot); 3.7 us of that is the second output plane (the sum), which the model needs somewhere. NInfer does that add in the projection that produces the row. In the model, our fused norm+quantize runs at 17 to 18 us after a producer that already added the residual and at 27 to 28 us where it has to do the add itself (64 launches per chunk); the pin's norm runs at 10 us after every producer.
- So the remaining gap in port-map rows 1 and 6 is mostly where the residual add happens, not the norm or quantize bodies. Fix to try, exact by construction: have the FP8 output projection's final stage write the residual sum (round the projection to BF16, add, round), then use the direct fused path.
- Our default FP8 row quantizer at width 6144 is 12.2 us hot against 8.2 us for the port and 8.0 us for the pin. The `fp8-rows` selector value (only that role and width 17408): quantizer roles -1.06 ms per prefill in the trace; five pairs on p09: BF16 KV prefill -1.93 ms with identical tokens; FP8 KV prefill -0.63 ms with tokens diverging at index 8, and on that prompt acceptance fell 25.0 pp (15 more rounds, request about +251 ms). The traced prefill kernel sum rose 0.34 ms overall (unchanged kernels ran slower in that capture). The lane recommends keeping it off. It is a numerics change whose effect on acceptance is one prompt so far, so lead-run quality and 13-prompt suite stages are running before any decision.

## 18. FP8 split loop promoted at 2,048 visible keys (2026-12-01)

Source: `PORTS-2-FP8-SPLITLOOP-PROMOTE.md` (note removed 2026-12-02; result recorded here) (lead checked the racecheck summaries and exit files on Carrack; review pending the suite).

- Racecheck gate on the frozen image: 15 fresh-process runs, 0 hazards, no crashes (three split shapes x 3, the unsplit sibling x 3, the control x 3), with tile-distinct K and V and every output byte compared against the unsplit producer.
- Producer per launch, off -> on, by visible keys (one trace per arm, 16,384-token prompt): 2,048: 356.3 -> 346.7 us; 8,192: 1,528.6 -> 1,482.1 us; 16,384: 2,964.9 -> 2,861.7 us. Faster at every chunk, 2.7 to 4.3%.
- Policy: unset selector uses the split producer at and above 2,048 visible keys on the FP8 path; `off` forces unsplit; `on` forces split; BF16 KV unchanged.
- Short checks: tokens identical in 11 of 11 pairs including the BF16 control; FP8 prefill -1.47 ms at 8,192 tokens (4 of 5), -5.38 ms at 16,384 (5 of 5); operator check 28 of 28 byte-exact; fmt, check, Linux Clippy, no-console-print and tests exit 0.
- Lead-run 13-prompt suite, default minus off, FP8 KV, one executable and PTX (lead reduction of `carrack:.../ports-2/fp8-splitloop-promote/suite`): prefill -0.89 ms median (11 of 13 prompts; mean -3.2 ms with one disturbed off-arm run at +27 ms), TTFT -0.92 ms, tokens, rounds and acceptance identical on 13 of 13. Round time is +0.008 ms median and higher in the default arm on 12 of 13 prompts, which the change does not obviously explain (it only swaps the prefill producer); over about 73 rounds that offsets most of the prefill gain, so request time is -0.2 ms median (7 of 13). The same small shift shows in the lane's short pairs at 8K and 16K. Reviewed (`REVIEW-SPLITLOOP-PROMOTE.md` (note removed 2026-12-02; result recorded here): racecheck gate, threshold, diff, short pairs and suite all reproduce): the extra decode time is spread evenly across rounds (+0.009 ms per round, not a one-time cost) and sits almost entirely in the verify phase; nothing the selector changes reaches decode (same workspace, byte-identical KV cache and hidden state), so the likeliest cause is a code or allocation placement effect from resolving one more kernel handle, unconfirmed. A BF16 control whose arms differ only by the environment variable shows -0.005 ms per round, so shifts of this size are at the placement-noise level. Decision: keep the promotion as the FP8 default. Net at 8K and 256 outputs: TTFT -0.9 ms, request about -0.2 ms; at 16K: prefill -5.4 ms, request about -4.8 ms. Lesson: round-time differences under about 0.01 ms between configurations of one executable are not attributable to the change itself.
- Current cumulative worktree: `4b7288a10` + GDN gated-norm layout + draft small ops + draft K/V (default) + ports-3 selector (off) + FP8 split loop (default from 2,048 keys). Frozen build: `carrack:.../ports-2/fp8-splitloop-promote/frozen`.

Not started on purpose: moving the residual add into the FP8 output projection (section 17). It touches the FP8 prefill GEMM family, where the main worktree has uncommitted schedule experiments in progress.

## 19. FP8 row-quantizer subset stays off; no systemic tiny-kernel factor (2026-12-01)

**`MESH_SPECIALIZE_PREFILL_NINFER_QUANT=fp8-rows`** (lead-run stages, lead reduction of `carrack:.../ports-3/elementwise-diagnosis/{ab,suite}`; one executable and PTX). NLL gates all PASS. 13-prompt suite, fp8-rows minus off:

| KV | Prefill (median) | Prompts faster | Acceptance (median / mean) | Request (median / mean) | Tokens identical |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | -0.67 ms | 9 of 13 | -0.08 / -1.48 pp (range -38.4 to +20.2) | -0.1 / +15.8 ms | 1 of 13 |
| FP8 | -0.85 ms | 9 of 13 | -0.34 / -4.06 pp (range -25.0 to +9.0) | -2.9 / +59.4 ms | 0 of 13 |

It changes the generated tokens on 25 of 26 prompt and KV pairs and buys under 1 ms of prefill. Mean acceptance falls in both modes, by more than the 0.5 pp allowance, though with 13 prompts and swings of 20 to 40 pp per prompt that mean is not distinguishable from zero. Decision: stays off. A sub-millisecond prefill gain is not worth a target-numerics change with that acceptance spread. Several runs in this campaign show +19 to +23 ms prefill in one arm (other GPU jobs were interleaving), which is why medians are used.

**Tiny-kernel study** (`TINY-KERNEL-STUDY.md` (note removed 2026-12-02; result recorded here); 68 fixed-cost cases, five matched pairs, three trace inventories; not independently reviewed): no systemic factor. 128 against 256 threads per block is worth 0.014 to 0.029 us; shared-memory reservation, register count and grid shape less. Programmatic dependent launch raises summed device intervals by about 0.010 ms per round while lowering elapsed time, so kernel-sum gaps overstate our wall-time gap for those kernels. What remains is kernel-specific and small: GDN QK preparation (0.014 ms per round net of our faster convolution), decode MLP residual+norm (0.028), attention preparation (0.008). The MTP small-op gaps in the frozen trace were dominated by one 9.27 us gather and slow legacy norms that wave 1 already replaced.

Where the remaining gap is, after all studies: the NVFP4 projections. Decode gate/up and down are +0.15 ms per round against the pin and +0.19 against head (60 to 75% of the round gap); prefill down is +5.7 to +6.5 ms. Everything else is a list of items under 0.03 ms per round or 1.5 ms of prefill each.

## 20. NVFP4 projection study: three arithmetic-preserving experiments (2026-12-01)

Source: `NVFP4-STUDY.md` (note removed 2026-12-02; result recorded here) (pin's kernels compiled with nvcc and timed beside ours on eight real MLP weight sets, 256 launches per engine; outputs bit-exact on shared operands for three pairs and 35,651,550 of 35,651,584 for prefill gate/up; not independently reviewed). Nsight Compute could not read hardware counters (`ERR_NVGPUCTRPERM`, needs an admin setting), so the limiter explanations are diagnoses from source and timing, not counters.

| Pair | Ours | Pin | Gap per launch | Proposed change (arithmetic unchanged) | Cap per 8K / 256 request |
| --- | ---: | ---: | ---: | --- | ---: |
| Decode gate/up/SwiGLU (5 rows) | 66.45 us | 63.40 us | +3.05 us | each CTA handles two adjacent 8-channel groups sharing one staged BF16 activation tile (halves activation staging and CTA count) | 7.7 ms vs pin, 9.6 vs head |
| Prefill down/residual (2,048 rows) | 317.4 us | 293.3 us | +24.1 us | write the activation-scale plane as contiguous [256 tokens, 16 groups] tiles for this route (ours fetches 16-byte spans 1,088 bytes apart) | 5.4 ms |
| Prefill gate/up/SwiGLU (2,048 rows) | 609.2 us | 589.5 us | +19.7 us | drop the forced 128-byte L2 promotion on the weight-code maps; then the same scale-tile layout | 2.5 ms vs pin, 0 vs head |
| Decode down/residual (5 rows) | 38.75 us | 39.30 us | -0.55 us | none: we are faster in isolation; the in-model loss is not reproduced | 0 |

Do not retry the producer-warp or static-K ports of prefill down (four earlier notes: spill, neutral or slower).

## 21. Ports-4 and ports-5: decode bookkeeping and NVFP4 scale tiles kept (2026-12-01)

**Decode bookkeeping** (`PORTS-4-DECODE-BOOKKEEPING.md` (note removed 2026-12-02; result recorded here); selector `MESH_SPECIALIZE_MTP_DECODE_BOOKKEEPING`, on by default): target sampling 9.97 -> 2.00 launches per round, entry norm 2 -> 1, verify control folded; decode kernel time 16.662 -> 16.643 ms per round; p09 wall per round -0.021 ms (BF16 KV) and -0.039 ms (FP8 KV), three pairs each; tokens, rounds and acceptance identical; exactness for 1 to 5 rows, zero spill, four sanitizers and repo checks pass. Lead-run suite done (lead reduction of `carrack:.../ports-4/decode-bookkeeping/{ab,suite}`, default minus off, one executable and PTX): 13 prompts, round -0.019 ms BF16 KV (lower on 12 of 13) and -0.018 ms FP8 KV (13 of 13); request -1.4 and -1.2 ms median; p09 seven pairs round -0.023 and -0.011 ms (7 of 7 each); tokens, rounds and acceptance identical on 26 of 26 suite pairs and 14 of 14 p09 pairs. Three BF16 pairs were disturbed by stalls of 0.1 to 0.9 s (in different arms; cause not established), so medians are quoted; with those pairs removed the suite round delta is -0.021 ms (12 of 12) and request -1.47 ms. Reviewed in `REVIEW-PORTS-4-5.md` (note removed 2026-12-02; result recorded here): every timing, identity, exactness and reconstruction claim reproduces.

**NVFP4 experiments** (`PORTS-5-NVFP4.md` (note removed 2026-12-02; result recorded here); harness per launch over eight real weight sets, 256 launches each):
- E1, drop the 128-byte L2 promotion on gate/up weight-code maps: rejected, slower (+27 to +29 us against the pin instead of +21).
- E2, activation scales written and fetched as contiguous [256 tokens, 16 groups] tiles: KEPT for both prefill routes. Down 323.8 -> 315.9 us per launch (gap to the pin +20.8 -> +13.5); gate/up 610.4 -> 594.8 us (gap +20.0 -> +10.2). p09, three pairs per KV mode: prefill -4.97 ms (BF16 KV), -3.17 ms (FP8 KV); tokens, rounds and acceptance identical; bit-exact, zero spill, sanitizers clean.
- E3, two channel groups per CTA in decode gate/up: reverted, slower (67.4 against 66.5 us).
- Lead-run suite done (lead reduction of `carrack:.../ports-5/nvfp4/{ab,suite}`, default minus off, one executable and PTX): 13 prompts, prefill -4.47 ms BF16 KV and -4.24 ms FP8 KV (13 of 13 each), TTFT -4.4 and -4.2 ms, round time unchanged (+0.000 and -0.006 ms), request -4.5 and -4.7 ms (13 of 13 each); p09 seven pairs prefill -3.8 and -4.6 ms (7 of 7 each); tokens, rounds and acceptance identical on 26 of 26 suite pairs and 14 of 14 p09 pairs. The largest bit-identical gain so far. Reviewed in `REVIEW-PORTS-4-5.md` (all numbers reproduce; every reader of the scale plane on both routes was switched; rejected experiments fully reverted); the one open racecheck gate item, the static ordering record for the two tiled-scale entries, is filed as `RACECHECK-E2-ORDERING.md` (note removed 2026-12-02; result recorded here).

## 22. Standing after ports 1 to 5 (2026-12-01)

See `STANDING-20261201.md`. Candidate against frozen, 13 prompts: request -10.8 ms (BF16 KV) and -13.2 ms (FP8 KV), TTFT -8.4 and -9.7 ms, round -0.037 and -0.035 ms, tokens identical on 26 of 26. Candidate against the pin: TTFT +23.8 / +22.2 ms, round +0.082 / +0.237 ms. Against head: TTFT +19.1 ms both, round +0.190 / +0.323 ms. Next: re-attribute the candidate per kernel on the matched prompt (`MATCHED-ATTRIBUTION-2.md` (note removed 2026-12-02; result recorded here)) and re-rank what remains.

## 23. Re-attribution of the candidate (2026-12-01)

Source: `MATCHED-ATTRIBUTION-2.md` (note removed 2026-12-02; result recorded here) (p09; candidate BF16 and FP8 traces plus a pin drift control; `carrack:.../matched-attr-2`, all captures exit 0; review started). Candidate BF16 matches the other engines' 256 tokens in 71 rounds and is 0.080 ms per round behind the pin and 0.188 behind head, which agrees with the independent suite (+0.082, +0.190).

Largest remaining gross gaps against head, ms per 8K/256 request: prefill norm/quantize/elementwise 9.7; decode NVFP4 gate/up 9.6; decode GDN recurrence 8.2; decode MLP norm 8.0 (2.4 netted against head's separate quantize); decode GDN QK prepare 4.3; prefill NVFP4 down 4.0; decode NVFP4 down 3.5; MTP norms/residual/SwiGLU 3.1; prefill attention 2.6; decode attention partial 2.3. Gross kernel costs, not additive wall time.

FP8 KV (indicative: the pin's FP8 trace is a different prompt): the roles that are worse than on BF16 are the attention ones: partial/fused append +0.080 ms per round (16 launches), MTP attention partial +0.050, QK norm/RoPE/KV write +0.030. Next code lane: `ports-6/fp8-decode-attn`, side-by-side harness first.

Review (`REVIEW-STANDING-ATTR-2.md`): the standing table and the BF16 attribution tables reproduce. Two corrections. (1) The FP8 attention attribution is NOT established: the pin's FP8 trace is a different prompt and trajectory, and swapping only the pin's prompt moves the FP8 round gap by 0.056 ms, as large as the biggest attention row. It is a lead only (our target partial is a vector kernel where the pin uses a grouped MMA); the ports-6 lane must reproduce any gap per launch on identical inputs before changing code. (2) Our request time includes 2.6 to 2.9 ms after the last token that NInfer's does not; with acceptance taken out the candidate is about 32 ms behind the pin on BF16 (23.8 ms TTFT, 0.082 ms per round over about 73 rounds, and that post-token time). Study started: `HOST-OVERHEAD-STUDY.md`.

## 24. Host time outside the kernels (2026-12-01)

Source: `HOST-OVERHEAD-STUDY.md` (p09 candidate traces plus the 104 standing receipts; accounts for 97.5% / 91.9% of pre-token and over 99% of post-token time, BF16 / FP8 KV; no code edits; not independently reviewed).

- Before the first token: fresh target, draft and hidden arena allocations cost 2.94 ms (BF16 KV) / 0.87 ms (FP8 KV). This is the 1.8 ms BF16 excess.
- After the last token: three frees and two graph destructions cost 3.68 / 3.06 ms. Context fences are microseconds.
- Both exist because the benchmark runs its warmup on a disposable session and then builds a fresh one for the measured request. NInfer keeps its engine state from warmup to the measured request (0.3 ms after the last token).
- An existing switch, `MESH_SPECIALIZE_MTP_SESSION_REUSE=on` (default off), reuses the completed session's storage: old KV stays, only the cursor resets. Estimated saving 5.1 to 6.1 ms (BF16) and 3.1 to 3.8 ms (FP8) per request, unmeasured.
- Proposed patches (not applied): `patches/host-overhead-reuse-mtp-arenas.patch` (make reuse the benchmark default, destroy bound graphs at teardown) and `patches/host-overhead-fp8-status-fast-zero.patch` (0.02 to 0.06 ms, FP8 only).
- Lead-run A/B started with the switch only, no code change: candidate build, 13 prompts, both KV modes, off against on (`carrack:.../host-overhead/session-reuse`). Keep rule: tokens, rounds and acceptance identical on every pair, prefill kernel work unchanged (it must still recompute the whole prompt), every run exits 0.
- Caveat for qualification: this changes the benchmark's session protocol between warmup and the measured request, which was set deliberately (`warmup_protocol_change` in the receipts). It makes our protocol match NInfer's, but numbers with it on are not comparable with earlier qualified numbers.

## 25. Ports-6: FP8-cache decode attention (2026-12-01)

Source: `PORTS-6-FP8-DECODE-ATTN.md` (same-input harness against the pin's compiled kernels at the same KV position; lead checked `stages.ready` hashes, 25 validation exit files all 0, selectors in `run.sh`; review pending). All three gaps reproduce in isolation, so the lead from section 23 holds in direction.

- KEPT, draft one-row attention uses the existing warp-query kernel (`MESH_SPECIALIZE_MTP_FP8_WARP_QUERY`, on by default): 25.46 -> 12.04 us per launch (pin 8.98); bit-identical partials and outputs; 164 -> 80 registers.
- KEPT, target partial scale-load hoist (`MESH_SPECIALIZE_KV_FP8_VERIFY_HOIST_SCALES`, on by default): 22.75 -> 22.21 us at five rows; bit-identical. The target partial is still 4.8 to 6.9 us per launch behind the pin's grouped MMA with fused append (16 launches per round, about 0.08 to 0.11 ms per round): the largest FP8-specific item left, and closing it means a different kernel structure.
- REVERTED, Q/K warp finish: synccheck failed.
- p09, three pairs per KV mode: FP8 KV round -0.028 ms, request -3.4 ms; BF16 KV unchanged (neither selector touches BF16 dispatch); tokens, rounds and acceptance identical on 6 of 6. Lead-run suite started.

**Session reuse A/B result (2026-12-02; lead reduction of `carrack:.../host-overhead/session-reuse`, 52 runs, all exit 0, one executable and PTX, candidate build `ports-5/nvfp4/frozen`; on minus off, 13 prompts, medians).**

| | BF16 KV | FP8 KV |
| --- | ---: | ---: |
| After the last token | -3.14 ms (3.15 -> 0.01; 13 of 13) | -2.88 ms (2.89 -> 0.01; 13 of 13) |
| Pre-token time outside prefill | -2.43 ms (2.55 -> 0.13; 13 of 13) | -0.60 ms (0.72 -> 0.13; 13 of 13) |
| Target prefill | +1.01 ms (slower on 12 of 13) | +0.46 ms (slower on 10 of 13) |
| TTFT | -1.39 ms (12 of 13) | -0.16 ms (8 of 13) |
| Round | -0.001 ms | -0.002 ms |
| Request | -4.56 ms (13 of 13) | -3.37 ms (12 of 13) |
| Tokens, rounds, acceptance identical | 13 of 13 | 13 of 13 |

Open: (1) target prefill is slower with reuse on, which gives back 0.5 to 1.0 ms; cause unknown. (2) The warmup uses the SAME prompt as the measured request, so identical tokens here do not show that reuse is correct after a DIFFERENT prompt (stale state from the same prompt would be invisible). Study started: `SESSION-REUSE-STUDY.md`. Until both are answered the switch stays off by default and standing tables report it separately.

## 26. Ports-7: no further NVFP4 prefill change qualified (2026-12-01)

Source: `PORTS-7-NVFP4-PREFILL-2.md` (note removed 2026-12-02; result recorded here) (86 timing traces, ablations on both engines; worktree left unchanged, verified by the lead: same 62 files, +1314/-402 as before the lane; no `stages.ready`).

- Remaining gaps confirmed: down +13.7 us per launch, gate/up +9.9 to +11.9 us.
- Trials, all bit-identical, all rejected on timing: packed BF16 rounding in the epilogue (within run-to-run spread), the pin's narrow weight-scale box (3 to 15 us slower), the pin's K128 load cadence (4 to 16 us slower).
- Ablations: on down, removing the weight-scale path narrows the gap by 4.6 to 6.1 us and removing the final stores by 4 to 6 us (may overlap); removing the residual read saves the pin 18.6 us but us only 3.6 us, and the pin writes its output in place over the residual. On gate/up, the stores explain 2 to 3 us and the rest is unassigned. Our entries use 227 and 229 registers against the pin's 168.
- Untested lead: writing the down output in place over the residual buffer, as the pin does (a host buffer-ownership change; about 1 ms of prefill if the whole store difference is recovered). Not pursued now: prefill NVFP4 has had three rounds and what is left is about 5 ms across two kernels with no identified cause.

Next code lane: the parked GDN recurrence change (`GDN-REPRESENTATION-SPEC.md` (note removed 2026-12-02; result recorded here)), now the largest decode item against head (8.2 ms per request, 0.115 ms per round) with a reviewed spec. It adopts the pin's arithmetic, so it is a numerics change: selector off by default, judged on NLL gates and the 13-prompt suite.

## 27. Ports-8: GDN recurrence operands stopped at the timing gate (2026-12-01)

Source: `PORTS-8-GDN-RECURRENCE.md` (note removed 2026-12-02; result recorded here) (same-input harness, seven repeats of 256 launches per arm and width, synthetic inputs in the verify geometry; lead checked the harness source, logs and exit files on Carrack and that the worktree is unchanged; no `stages.ready`).

| Rows | Ours, prepare + record | Pin record | Candidate (pin's operands, our state contract) | Saving |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 7.90 us | 4.35 | 6.79 | 1.11 |
| 3 | 8.62 | 5.21 | 7.59 | 1.03 |
| 4 | 8.95 | 6.04 | 8.44 | 0.51 |
| 5 | 9.46 | 6.91 | 9.40 | 0.05 |

- Per layer; 48 layers per round. With MTP4 nearly every round verifies five rows, where the saving is 0.05 us per layer (0.03 after charging the fold): nothing. The candidate matched the pin bit for bit on readout and raw K, so the operands are not where the pin's speed comes from. This is the third GDN recurrence attempt without a gain; the operand change is closed.
- What the ablations show instead: at five rows our two state writes (snapshot and final state) cost 2.30 us of the 2.50 us gap to the pin, which writes no state in its record kernel and folds every round. Without them our kernel is 0.13 us behind the pin. Over 48 layers that is 0.110 ms per round, about 8 ms per request, in both KV modes.
- Next: `ports-9/gdn-state-writes`: can one of the two writes go (for example by alternating state buffers so the untouched input is the snapshot) with bit-identical state and outputs.

**Session reuse study (2026-12-01; `SESSION-REUSE-STUDY.md`; lead read the raw cross-prompt comparison `carrack:.../host-overhead/session-reuse-study/cross-diff.tsv` and checked all 25 exit files are 0; not independently reviewed).**

- A/B reproduces with an independent reducer: request -4.56 ms (BF16 KV), -3.37 ms (FP8 KV).
- Correct after a different prompt: 8 of 8 cross-prompt pairs (4 per KV mode: two equal-length, one shorter-then-longer, one longer-then-shorter with over 2,000 stale KV rows beyond the new cursor) give identical tokens, rounds and per-round acceptance with reuse on and off. State inventory: KV is retained and masked by the cursor; GDN recurrent and convolution state is the only state read before being rewritten, and the reuse path zeroes it. Caveats: the stock switch rejects a different prompt LENGTH; unequal lengths ran on a scratch build with `patches/session-reuse-cross-prompt-check.patch` (not applied), which replaces the hidden export. Covers greedy MTP4 only.
- Shutdown: stock binary with reuse on passes memcheck with zero errors and zero leaked bytes; the teardown patch is tidier ownership, not required.
- Slower prefill is NOT timer placement: the same kernels launch in both arms and the reset is outside the timer; the existing projection and MLP kernels simply run slower (kernel sum +1.7 ms BF16, +1.9 to +2.1 ms FP8 on p09). Cause not established. Net is still -4.6 / -3.4 ms per request.
- Decision: the code default stays off for now (it changes the warmup protocol that earlier qualified numbers used). Standing tables against NInfer will carry a reuse-on line as the matched protocol, since NInfer retains its state; at requalification the retained-session protocol is used and labeled. General (server) reuse stays opt-in: mixed lengths, error recovery and non-greedy paths are untested.

## 28. Ports-9: GDN split state, implemented, qualification interrupted (2026-12-02)

Source: `PORTS-9-GDN-STATE-WRITES.md` (lead read the note and the worktree status; Carrack evidence NOT yet checked by the lead because a Carrack reservation was in force; review of the diff started on the Mac only).

- Harness, five rows, per layer: control 8.71 us; omit snapshot 7.89; omit final 7.57; write the final state to a second buffer and keep the input as the snapshot 7.57 (saves 1.14 us, 0.055 ms per round over 48 layers). Cache-policy store variants: no gain.
- Implemented: `MESH_SPECIALIZE_GDN_VERIFY_SPLIT_STATE` (on by default, `off` restores the in-place kernel and snapshot store). The record kernel leaves its input state untouched and writes the final state to an alternate bank (144 MiB extra, allocated once per session); only the GDN recurrent addresses alternate.
- Evidence so far (lane's): 56-round mixed full, partial and zero acceptance state proof, raw-byte equal on every plane; three sanitizers; BF16 p09 trace; three BF16 p09 pairs: round -0.1225 ms, request -7.8 ms, TTFT -0.4 ms, tokens, rounds and per-round acceptance identical 3 of 3. That is twice the harness estimate and the largest decode gain so far; treat as unconfirmed until the suite and review.
- Not done: FP8 p09 pairs, p04 (low acceptance) pairs, racecheck if required, Mac repo gates, `run.sh`, `stages.ready`, `cumulative.patch`. The lead de-queued the lane's idle qualification chain at 02:00:37Z for the Carrack coordination hold, and the lane then ended its turn. Resume after the Provisions release with a new lane (the old lane's recovery script: `/tmp/ports9-gdn.rbyNqagt/resume-model.sh` on the Mac).

**Review of the ports-9 diff (`REVIEW-PORTS-9-DIFF.md` (note removed 2026-12-02; result recorded here), Mac only, 2026-12-02).** Split-state correctness: PASS at source level (input plane never written when split; every destination byte written before any read; bank alternation, fold tables, cached graph pointers, prefill hand-off and session-reuse reset all consistent). Mac gates pass (fmt, check, Linux clippy, 1,330 lib tests; the Linux-only CUDA module tests do not run on the Mac). Defects: D1, the N5 verify-recovery diagnostic now always refuses, selector on or off, because the fold table grew from 3,072 to 12,288 B and a frozen allocation constant no longer matches (`verify_check/recovery/admission.rs:59-62`, `fold.rs:144,150-152`); production decode unaffected. D2 (minor), selector off is not the exact old allocation. Fix for both: allocate the four table variants only when the split entry is resolved. Unproven and owed before this counts: a host-level test of bank publication across a real session; session reuse on with two different prompts and banks active; error or abort between verify and fold; Linux-only unit tests; FP8 and low-acceptance pairs; +144 MiB headroom at the largest qualified context; the Carrack artifacts listed under "Needs Carrack".

**Fix for D1 and D2 (`PORTS-9-FIX-D1.md` (note removed 2026-12-02; result recorded here), 2026-12-02).** The fold table and graph slots now grow only when the split entry is resolved; the N5 recovery diagnostic keeps its frozen constant and refuses by name under split. Lead reran the five Mac gates: all exit 0 (1,330 lib tests). The new tests are Linux-only and have not run; a rebuild, those tests and one recovery-diagnostic run with the selector off and on are owed on Carrack after the hold.

**Ports-6 lead-run suite (2026-12-02; lead reduction on the Mac from a copy of `carrack:.../ports-6/fp8-decode-attn/{ab,suite}` at `/tmp/ninfer-carrack-mirror/fp8-decode-attn`; 80 runs, all exit 0, one executable and PTX matching `stages.ready`; default minus both opt-outs, medians).** FP8 KV: round -0.019 ms on the 13 prompts (lower on 12 of 13) and on the seven p09 pairs (7 of 7); request -0.68 ms (10 of 13) and -1.74 ms on p09 (7 of 7); tokens, rounds and acceptance identical 13 of 13 and 7 of 7. BF16 KV: unchanged, as expected (round -0.003 ms; tokens identical 13 of 13 and 7 of 7). Smaller than the lane's three short pairs (-0.028 ms). Several runs carry stalls of 13 to 900 ms in one arm (the GDN lane was compiling and taking GPU slices during this campaign), so only medians are meaningful. Kept as the default. Review started on the Mac only.

**Review of ports-6 (`REVIEW-PORTS-6.md` (note removed 2026-12-02; result recorded here), Mac only, from the local copy; 2026-12-02).** Code: both changes exact as argued; selectors behave as claimed; the reverted Q/K experiment is absent; every number the lead quoted reproduces. Corrections to the lead's reading: (1) the FP8 suite request median of -0.68 ms is not evidence of a gain, because BF16 KV, which runs identical kernels in both arms, shows the same -0.685 ms; the decode-side effect is request minus TTFT, -1.35 ms on FP8 (12 of 13) against -0.30 ms on BF16, so about 1 ms net. (2) Of the -1.74 ms on p09, -0.85 ms is a prefill shift the change cannot cause; the decode part is -1.02 ms, which matches -0.019 ms over 56 rounds. (3) The disturbed pairs are not all in one arm; without them the round delta is -0.0196 ms (12 of 12). What stands: FP8 KV round -0.019 ms, about 1 ms per request at this workload, bit-identical. Unproven locally: the kernel timing tables and the disassembly-hash claim (the traces and images were not in the copy). Lesson, again: judge decode changes on round time and on request minus TTFT, never on request time alone; the request metric has a noise floor near 0.7 ms on this suite.

**Ports-6 hoist selector fix (`PORTS-6-FIX-HOIST-PARSE.md` (note removed 2026-12-02; result recorded here), Mac only, 2026-12-02).** `MESH_SPECIALIZE_KV_FP8_VERIFY_HOIST_SCALES` is now validated at native MTP startup beside the warp-query selector, so a bad value is rejected in every KV mode; valid values dispatch as before. `kv-fp8-verify-v2-check` now covers verify rows 2 to 5. Three files changed. Lead reran the five Mac gates: all exit 0, 1,332 lib tests (two new parser tests ran on macOS). Owed on Carrack: rebuild the operator tool and run the extended exact check once. Side note: the worktree's 11 new files are now intent-to-add in the git index (a lane ran `git add -N` after 03:49Z); nothing is staged with content or committed; left as is and reported to the user.

**Ports-9 resume on Carrack (2026-12-02, under board reservation `ninfer-speed-20261202-01`, 06:07Z to 10:07Z; `PORTS-9-RESUME.md`; lead checked the exit files under `carrack:.../ports-9/gdn-state-writes/resume/{checks,logs,proof}`).** Passed: rebuild from the current worktree (frozen xtask `34d13121`, PTX `2746d29d`); in-place entry instruction equality; Linux `cargo test -p mesh-specialize --lib` (2,168 passed; the fold-table, graph-key, bank-layout and hoist-parser tests ran); N5 recovery diagnostic admitted with the split selector off (480 of 480, record 170,105,856 B) and refused by name with it on; `kv-fp8-verify-v2-check` with hoist on, rows 2 to 5, 23 cases all passed; 56-round mixed state proof exact under plain, memcheck, initcheck and synccheck. Open: no existing facility byte-compares the committed GDN state after a real request (the checker reads the canonical arena, not the current bank), so host publication across a real session is still proven only by token identity; the smallest hook is a per-layer digest in the bench receipt (not built). The proof fixture could not be recompiled in the new copy (missing include), so the proof used the earlier compiled driver against the rebuilt image. The lane ended with its 24 timing and reuse runs still going under a detached script; the lead queued the 80-run suite behind them (`lead-drivers/gdn-suite-driver.sh`) and will reduce both.

**Ports-9 fresh pairs (2026-12-02; lead reduction of `carrack:.../ports-9/gdn-state-writes/resume/{qualification,reuse}`; 24 runs, all exit 0, one executable `34d13121` and PTX `2746d29d`; default minus `MESH_SPECIALIZE_GDN_VERIFY_SPLIT_STATE=off`, medians with ranges).**

| KV | Prompt | Pairs | Rounds | Round ms | Request minus TTFT ms | Tokens, acceptance, per-round acceptance identical |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| BF16 | p09 | 3 | 71 | -0.123 [-0.124, -0.123] | -7.67 | 3 of 3 |
| BF16 | p04 | 2 | 61 | -0.122 [-0.125, -0.119] | -6.24 | 2 of 2 |
| FP8 | p09 | 3 | 56 | -0.112 [-0.117, -0.110] | -5.16 | 3 of 3 |
| FP8 | p04 | 2 | 92 | -0.120 [-0.121, -0.119] | -9.89 | 2 of 2 |

- The round gain is the same on a high-acceptance and a low-acceptance prompt and in both KV modes, with ranges of a few microseconds: about 0.12 ms per round, 5 to 10 ms per request at this workload. It is twice the isolated kernel estimate (0.055 ms), which is unexplained; the suite and review must confirm it.
- Session reuse with the alternate bank active (split on; reuse on against off, p09, one pair per KV mode): tokens, acceptance and per-round acceptance identical; reused_requests 1 in the on arm.
- Memory: the receipts report the same arena bytes (377,651,456) in both arms, so the 144 MiB alternate bank is not in that figure; headroom at capacity 40960 is still not established from receipts.
- If the suite confirms 0.12 ms per round: against the pin the candidate's BF16 round gap (+0.082 ms in the last standing table) turns into a lead of about 0.04 ms; FP8 goes from +0.237 to about +0.10 ms with the ports-6 gain; against head, BF16 +0.190 to about +0.07 and FP8 +0.323 to about +0.18.

**Ports-9 lead-run suite (2026-12-02, 07:17Z to 08:44Z; lead reduction of `carrack:.../ports-9/gdn-state-writes/resume/{ab,suite}`; 80 runs, all exit 0, one executable `34d13121` and PTX `2746d29d`; default minus `MESH_SPECIALIZE_GDN_VERIFY_SPLIT_STATE=off`, medians). 3D Pipeline independently checked the 80 rows and 40 pair identities.**

| KV | Set | Round ms | Request minus TTFT ms | TTFT ms | Tokens, acceptance and per-round acceptance identical |
| --- | --- | ---: | ---: | ---: | --- |
| BF16 | 13 prompts | -0.121 (12 of 13) | -7.82 (12 of 13) | -0.74 | 13 of 13 |
| BF16 | p09, 7 pairs | -0.122 (7 of 7) | -7.22 (7 of 7) | -0.15 | 7 of 7 |
| FP8 | 13 prompts | -0.118 (13 of 13) | -6.94 (13 of 13) | -0.86 | 13 of 13 |
| FP8 | p09, 7 pairs | -0.115 (7 of 7) | -5.37 (7 of 7) | +0.48 | 7 of 7 |

- One BF16 suite pair (p04) carries a 14 ms per round disturbance in one arm; without it BF16 is 12 of 12. Per-prompt round deltas otherwise range -0.07 to -0.13 ms (BF16) and -0.11 to -0.13 ms (FP8).
- KEPT as the default, pending review. This is the largest decode gain of the campaign: about 0.12 ms per round, 7 to 8 ms per request at this workload, bit-identical.
- Absolute medians of the default arm in this session: round 16.546 ms (BF16 KV) and 16.414 ms (FP8 KV); TTFT 584.4 and 581.8 ms. A same-session comparison against the NInfer pin is running (`carrack:.../standing-20261202`).
- Still owed: host-level byte comparison of the committed state after a real request (needs a digest hook), cross-prompt reuse with the alternate bank, the +144 MiB headroom figure, an explanation of why the model gain is twice the isolated kernel gain.

**Review of the ports-9 suite (`REVIEW-PORTS-9-SUITE.md`, Mac only, from the copied receipts; 2026-12-02).** No claim falsified; every lead number reproduces; identity holds on 52 of 52 pairs including the reuse pairs; arms differ only by the selector; `cumulative.patch` reproduces the worktree. The gain sits entirely in the verify phase, almost all of it in rounds with no fold, and the off arm runs at the speed of the pre-ports-9 build, so it is not an artifact of a slowed baseline. The doubled gain against the isolated kernel estimate has a consistent but UNPROVEN explanation: the harness kept the snapshot stores in L2, whereas in the model each round writes 144 MiB of state back to DRAM, so removing one of the two writes saves more there. The state-proof concern is closed (same driver bytes, same PTX bytes). Still open, by risk: a host-level byte check of the committed state after a real request; cross-prompt session reuse with the alternate bank; capacity accounting for the 144 MiB bank.

**Ports-9 follow-ups (`PORTS-9-FOLLOWUPS.md`, Mac only, 2026-12-02).** (A) `MESH_SPECIALIZE_BENCH_GDN_STATE_DIGEST=on` (default off) writes per-layer SHA-256 digests of the committed GDN recurrent state, read through the current bank, and of the convolution history, into the bench receipt; no work when off. (B) The 150,994,944-byte alternate bank is reported as `speculation.gdn_alternate_bank_bytes` and reserved from the paged-target budget where one is configured; nothing changes with the split selector off. (C) Raw-arena accessors (fork, the copy methods, read_region and variants, verify_zero, prefix checkpoint capture) return an error naming the split selector when the alternate bank is current. Twelve files plus two new ones; nothing staged. Lead reran the five Mac gates: all exit 0, 1,336 lib tests. Owed on Carrack: rebuild; Linux unit tests; digest comparison split off against on for p04 and p09 in both KV modes plus FP8 p05 (narrow verifies); and one session-reuse pair on the new build, because guard C now covers copy and zero methods and must not break the reuse reset when a request ends with the alternate bank current.

## 29. Standing against the pin after ports 6 and 9 (2026-12-02)

See `STANDING-20261202b.md` (52 runs, same session, lead reduction, not reviewed). Candidate minus pin, medians over 13 prompts: BF16 KV TTFT +23.5 ms, round **-0.059 ms** (candidate faster on 9 of 13: the first metric on which we lead the pin), at equal rounds +19.7 ms per request; FP8 KV TTFT +21.3 ms, round +0.102 ms, at equal rounds +27.7 ms. The remaining gap is prefill: about 21 to 24 ms of TTFT in both KV modes, plus about 4 ms after the last token (up from 3 ms; the alternate GDN bank's teardown, unverified) that session reuse would remove, plus 0.10 ms per round on FP8. Next targets in order of size: prefill (NVFP4 down and gate/up remainders, norm and quantize block, FP16-V round mode which is the user's), the post-token tail via session reuse, FP8 decode attention partial.

## 30. Standing against head, and session reuse (2026-12-02)

See `STANDING-20261202b.md` (second section; 78 runs, lead reduction, not reviewed). Candidate minus head, medians: BF16 KV TTFT +18.4 ms, round +0.053 ms; FP8 KV TTFT +18.3 ms, round +0.179 ms; at equal rounds including post-token time +27.4 and +34.5 ms per request, behind on every prompt. Session reuse: request -5.7 ms (BF16, 13 of 13) and -2.5 ms (FP8, 11 of 13), tokens and per-round acceptance identical 26 of 26 with the alternate bank active; it removes the 4.0 to 4.6 ms post-token tail and adds about 1 ms of prefill. Priorities now: (1) prefill, 18 to 24 ms of TTFT, which is 85% or more of what remains; (2) enabling session reuse once its cross-prompt check passes (about 3 to 6 ms); (3) FP8 decode rounds (0.10 to 0.18 ms).

## 31. Ports-10: follow-up build checked on Carrack; accessor guard breaks FP8 (2026-12-02)

Sources: `PORTS-10-FOLLOWUPS-CARRACK.md` (lane: rebuild, Linux tests and N5 passed; its benchmark steps were rejected for an argument-order mistake in its own runner) and the lead's rerun of those steps (`carrack:/home/ndizazzo/ninfer-speed-20261130/ports-10/followups/{lead,lead2}`, 18 runs, lead reduction).

- Rebuild: follow-up xtask `b6729bfa`; `probes.ptx` byte-identical to the candidate's (`2746d29d`). Linux lib tests 2,171 passed. N5 diagnostic with split off: PASS.
- **BF16 KV, state digests (the review's item 1): PASS.** With `MESH_SPECIALIZE_BENCH_GDN_STATE_DIGEST=on`, split off against default on p09 and p04: recurrent and history digests equal, tokens and per-round acceptance identical. Session reuse on (new build, p09): ran, reused_requests 1, digests and tokens equal to the reuse-off run. `gdn_alternate_bank_bytes` 150,994,944 with split default, absent with split off; no digest field when the variable is unset.
- Timing sanity, BF16 p09, new against previous build: round 16.519 and 16.517 ms against 16.519 and 16.515 ms.
- **FP8 KV: FAIL, regression in the follow-up build only.** Every FP8 run with split default exits 1 with "raw state access requires the canonical GDN bank; rerun with MESH_SPECIALIZE_GDN_VERIFY_SPLIT_STATE=off": the three digest runs, the reuse run, and a plain run with no digest. FP8 with split off passes, and the previous build (`34d13121`, without the guard) passes the same plain FP8 run. Cause: guard C refuses every raw-arena access while the alternate bank is current, and the FP8 KV path makes such an access for non-GDN data on each request. The candidate build used for all standing numbers predates the guard and is unaffected.
- Next: narrow the guard to accesses that overlap a banked `.gdn.recurrent` region (Mac lane), then rerun on Carrack: FP8 plain run, FP8 digests on p04, p09 and p05, FP8 reuse, and the cross-prompt reuse check.

**Narrowed guard (`PORTS-10-NARROW-GUARD.md`, Mac only, 2026-12-02).** Cause of the FP8 failure: `KvFp8::check_encode_status` (`stream_forward/kv_fp8.rs:272`) copies each attention layer's K and V encode-status entries through `copy_region_to` on every forward; BF16 has no such copy. The guard now refuses a raw range only when it overlaps `.gdn.recurrent` bytes committed to the alternate bank; whole-state fork and prefix-checkpoint capture still refuse while the alternate bank is current. Three files. Lead reran the five Mac gates: all exit 0, 1,337 lib tests. Not yet run on a GPU: board request `ninfer-speed-20261202-03` filed (45 minutes after Provisions' handback) for a rebuild, Linux tests, a plain FP8 run, FP8 state digests on p04, p09 and p05, and FP8 session reuse.

## 32. Fixed follow-up build passes on FP8 and BF16 (2026-12-02)

Lead-run under board reservation `ninfer-speed-20261202-03` (14:32Z to 14:54Z); one lead script, `carrack:/home/ndizazzo/ninfer-speed-20261130/ports-10/followups2` (logs/, lead/); lead reduction; not independently reviewed. Build from the worktree with the narrowed guard: xtask `66ed6c2e`, `probes.ptx` `2746d29d` (unchanged). Linux lib tests 2,172 passed. 12 benchmark runs, all exit 0.

- **Plain FP8 run on the new build: passes** (it failed with the broad guard). Tokens and per-round acceptance identical to the previous candidate build; round 16.345 against 16.347 ms.
- **FP8 state digests, split off against default, on p09, p04 and p05:** recurrent and history digests equal, tokens and per-round acceptance identical, on all three. With section 31's BF16 result (p09, p04) the review's item 1 is closed in both KV modes: the committed GDN state after a real request is byte-identical with the split selector off and on.
- **Session reuse on, new build:** FP8 and BF16 both run, reused_requests 1, digests and tokens equal to the reuse-off runs.
- Still owed: cross-prompt session reuse with the alternate bank (`resume/cross-reuse.sh`, needs a scratch build with the cross-prompt patch); an independent review of sections 31 and 32; the DRAM-counter check of the doubled gain (needs admin counter access).
- **The worktree is now a valid candidate again** (the narrowed guard is verified on a GPU). The newest frozen build is `ports-10/followups2/frozen`; it is the previous candidate plus diagnostics, accounting and the guard, with identical kernels and timing.
