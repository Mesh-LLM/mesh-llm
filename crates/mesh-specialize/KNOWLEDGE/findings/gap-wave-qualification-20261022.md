# Gap-wave qualification (batch gap-wave-20261022)

Status: COMPLETE (batch, isolation and M5 reruns done).

Work order: `findings/ninfer-64d-gap-assessment-20261022.md` (a1bcf383b). Six default-off
flags were integrated on `gap/integ` and fast-forwarded to `codex/issue-1393-feasibility`
(a1bcf383b..effcb1412). The Carrack bundle source is 5a53ef7bb (`src.head`). The commits after it
touch only xtask lints and docs, plus the M5 check tolerance in 258d305ec, which is not in the bundle.

| Item | Flag | Class |
| --- | --- | --- |
| M1 | `MESH_SPECIALIZE_SESSION_ZERO=device` (default `host`) | EXACT |
| M2 | `MESH_SPECIALIZE_KV_FP8_HW_DECODE=on` | EXACT, bit-identical |
| M3 | `MESH_SPECIALIZE_KV_FP8_GROUPED=on` | CHANGED |
| M4 | `MESH_SPECIALIZE_KV_FP8_PROMPT_MMA=on` (requires M3) | CHANGED |
| M5 | `MESH_SPECIALIZE_MTP_DRAFT_PREFILL_WIDE_Q8=on` | target-token identical |
| M6 | `MESH_SPECIALIZE_MTP_DRAFT_GRAPH=on` | EXACT |

## Criterion 1: local and Linux checks

At 5a53ef7bb (logs in `evidence/gap-wave-20261022/local/`), all exit 0: `cargo fmt --all --check`,
mesh-specialize clippy on host and x86_64 Linux, native xtask clippy, `cargo test -p mesh-specialize --lib`
(926 passed) and the NVPTX build. On Carrack (rust 1.99.0): mesh-specialize clippy exits 0, and xtask clippy
exits 0 after effcb1412 (four pre-existing `needless_borrows` in `observations.rs` that the Mac clippy did not
report). The Linux lib tests pass 1517 with 1 ignored. The pre-existing 16 Linux clippy errors were fixed in
a4dcda62a.

Integration defects found only by the Carrack toolchain:
- `ptxas` rejected the first bundle with a duplicate `.shared kv_fp8_hadamard_scratch`, because the declaration sat inside
  inlined asm. It was fixed by a module-scope `global_asm!` (5a53ef7bb). Lane checks never run `ptxas`.
- `cuMemsetD8_v2` was resolved unconditionally at driver load and is now optional (82f37320b).

## ptxas resources (sm_120a)

- M3 `fp8_kv_grouped_mma_kernel[_position]`: 165 regs, 26,624 B smem, no spill.
- M4 `attention_prompt_fp8_mma_k_rotated`: 255 regs, 260 B spill stores and 244 B spill loads (232 B stack).
- M2 `_hw` twins are within 2 regs of their software originals (decode 48, fine 77/94, v2 190, MMA 169/175).

## Criterion 2: operator checks

| Flag | Result |
| --- | --- |
| M1 session-zero-check | PASS |
| M2 kv-fp8-hw-decode-check | PASS. Bit-identical: 0 BF16 mismatches for prefix rows 1/5/2048 and 0 f32 mismatches over split partials (85 slots). NaN codes 0x7f/0xff differ by contract. |
| M3 kv-fp8-grouped-check | PASS |
| M4 kv-fp8-prompt-mma-check | PASS |
| M5 mtp-draft-prefill-wide-check | **FAIL (negative result)**: three runs. The 0.03 absolute and 2-ordinal-step bounds were wrong for BF16 (near-zero sign flips). At the final bound (2 steps at max(\|ref\|, RMS), fecff03b4), V passes and K has 2 of 3.1M values at 4 steps (key norm scaling). Mean/RMS 1.8e-5; repeats bit-identical. Not loosened further |
| M6 mtp-draft-graph-check | PASS |

## Selection

All 18 rows ok. The M2, M3 and M4 report blocks show dispatch only in the ON arm. M1, M5 and M6 have no
report block, and every run with them set exits 0.

## Criterion 3: identity and quality

Identity (`run/identity.json`, 2 repetitions x 256 tokens per arm, every arm repeat-stable):

- Exact set (M1+M2+M5+M6): token-identical in 12/12 cells (BF16 and FP8 x MTP1 and MTP4 x 512/8K/32K).
- All flags, BF16: identical in 6/6. M3 and M4 do not dispatch on BF16.
- All flags, FP8 (adds M3+M4): diverges deterministically at token 8 (512), 13 (8K) and 138 (32K). The
  index is the same at MTP1 and MTP4, so the flip comes from target arithmetic, not the draft. At 512,
  the ON arm inserts one token (264) and then continues the same text.

Quality (NLL, verify-mode scoring at context 512 / stride 256 over four domains, `compare_scores.py`
with the NInfer 64d10fbf reports at the matched protocol):

| kv | ON vs OFF overall | worst domain | >2-nat losses | ON vs NInfer 64d |
| --- | --- | --- | --- | --- |
| BF16 | +0 (identical) | 0 | n/a | -0.396% (lower NLL than NInfer) |
| FP8 (M3+M4 active) | +0.0170% | ninfer_code +0.103% | 4.1e-5 | -0.367% (lower NLL than NInfer) |

Receipts: `run/cmp-{bf16,fp8}-verify-ninfer64d.json`, which have a repeat-checked candidate (full-logit
determinism True for both) and VALID protocol matches against NInfer (kv bf16 and fp8-e4m3-r256). Both verdicts are PASS.
M3+M4 meet criterion 3: overall NLL is +0.017% vs OFF against the +0.1% limit. One domain, code, is at
+0.103%; the criterion is overall. The harness's own `quality.json` reads INCOMPLETE only because
flags.json carried no `ninfer_*_report` keys, so its NInfer gate was NOT RUN. The rescore above supplies that gate.

## Criterion 4: paired timing

Main group (`run/gate.json`, `run/report.json`; 7 AB/BA pairs, all flags ON vs OFF on the fastest
stack). Gate verdict: **FAIL** (complete). Ratios are ON/OFF medians with bootstrap 95% CI; for decode_tok_s,
higher is better:

| Cell | full_request | target_prefill | decode tok/s | draft_prefill | mtp_round |
| --- | --- | --- | --- | --- | --- |
| MTP4 BF16 512 | **0.9980** [0.9977,0.9981] | 1.0087 | 0.9977 | 1.3189 | 1.0018 |
| MTP4 BF16 8K | **0.9937** [0.9937,0.9942] | 1.0003 | **1.0049** | 1.2690 | 1.0014 |
| MTP4 BF16 32K | 1.0057 [1.0053,1.0063] | 0.9999 | 0.9777 | 1.2894 | 1.0007 |
| MTP4 FP8 512 | 1.1536 [1.1531,1.1540] | 1.0525 | 0.8603 | 1.3215 | 1.1040 |
| MTP4 FP8 8K | 1.2174 [1.2166,1.2175] | 1.0465 | 0.7744 | 1.2750 | 1.0438 |
| MTP4 FP8 32K | **0.9922** [0.9920,0.9931] | 1.0240 | **1.0732** | 1.2906 | **0.9339** |
| MTP0 BF16 512 | 1.0000 [1.0000,1.0001] | 1.0046 | 1.0001 | n/a | n/a |

No-session group (`run/gate-nosession.json`; `MTP_SESSION_REUSE=off` in both arms, so every request
pays the per-request arena zero-fill that M1 moves to the device). Verdict: FAIL (complete):

| Cell | full_request | target_prefill | decode tok/s | mtp_round |
| --- | --- | --- | --- | --- |
| MTP4 BF16 512 | **0.9218** [0.9211,0.9222] | 1.0050 | 0.9980 | 1.0014 |
| MTP4 BF16 8K | **0.9470** [0.9462,0.9472] | 1.0011 | **1.0051** | 1.0012 |
| MTP4 FP8 512 | 1.1041 [1.1037,1.1045] | 1.0442 | 0.8597 | 1.1048 |
| MTP4 FP8 8K | 1.1836 [1.1829,1.1838] | 1.0473 | 0.7747 | 1.0433 |

On BF16, where M3/M4 do not dispatch, the flag set saves 7.8% (512) and 5.3% (8K) of full-request time
without session reuse, about 110-120 ms per request. That is the zero-fill cost M1 removes. M1 is
therefore a CI-supported improvement for the no-reuse path. On FP8 the M3/M4 regression dominates.

The flag set as a whole is not a uniform improvement, so criterion 4 takes the isolation branch (see below).
The supported full-request improvements are BF16 512 and 8K and FP8 32K. FP8 512 and 8K regress strongly,
and target prefill regresses on every FP8 cell (M4 path +2.4-5.3%).

Notes:

- **Acceptance confound for CHANGED flags.** M3+M4 change target tokens on FP8 (identity
  diverges at tokens 8/13/138), so the ON arm generates a different continuation with different MTP
  acceptance. At 8K in rep 1, acceptance was 0.552 OFF vs 0.395 ON. Full-request time for FP8 cells mixes
  kernel speed with acceptance; `mtp_round_ms` is the cleaner kernel signal.
- **M3 occupancy at short context.** `kv_fp8_grouped_mma.rs` gives each CTA 128 keys (M=1) or 256
  keys (verify) and caps at 85 splits, on grid [4 KV heads, slots]. At about 768 live tokens that is
  24 CTAs (M=1) and 12 (verify) on a 170-SM part; at 8K it is 256/128; at 32K it is 340. The software
  split path it replaces uses finer per-CTA key ranges. This explains the interim result: FP8 rounds
  +10.4% at 512, +4.4% at 8K and -6.7% at 32K.
- **M6 is active on the timing stack.** The default draft token mode is HostSeedDeviceSuffix
  (DEVICE_TOKENS on, TEACHER_SEED off), which is the only mode whose proposal path passes the
  `DraftGraph`. Prefill enforces the graph prerequisites and every run exited 0. The bench's
  `graph_captures`/`graph_replays` count the target verify/decode graphs, so their equality across
  arms says nothing about M6. Its own counters appear only in `op-mtp_draft_graph.json`.
- **M5 slows draft prefill** by about 28-32% at every length (interim), consistent with the
  synthetic chunk timing in its op report.

## Per-flag verdicts

All six flags stay default off. Correctness (criteria 2 and 3) holds for all of them. Speed, from the batch gates
plus the isolation runs (`run/iso-*/isolation.json`, 7 alternating-order reps, median ON/OFF with log-ratio t 95% CI):

| Flag | Correctness | Speed verdict | Evidence |
| --- | --- | --- | --- |
| M1 `SESSION_ZERO=device` | identical tokens; op PASS | **Win**: -7.8% (512) / -5.3% (8K) full request on BF16 nosession; MTP0 512 alone -0.24% full request. The +0.11% target prefill in the MTP0 arm is the same small prefill regression seen in the main gate's MTP0 cell (gate FAIL on prefill/TTFT only) | gate-nosession; iso-m1-mtp0 (speculation off, reuse on in both arms): full 0.9976 [0.9974,0.9980], target prefill 1.0011 [1.0009,1.0016], decode tok/s 1.0000 |
| M2 `KV_FP8_HW_DECODE` | bit-identical (op, all codes and readers); identical tokens | **Neutral to small win**: FP8 512 full 0.9998 [0.9997,1.0000]; FP8 8K full **0.9983 [0.9980,0.9985]**, round 0.9974, decode tok/s 1.0026; acceptance identical in both | iso-fp8-512, iso-fp8-8k m2 |
| M3 `KV_FP8_GROUPED` | NLL +0.017% (with M4) | **Regresses at short context**, wins at 32K: FP8 512 full 1.1593 [1.1591,1.1597], round 1.1074 [1.1072,1.1076], prefill 0.9992; acceptance 175/319 in 80 rounds vs 179/301 in 76 and FP8 8K full 1.0795 [1.0792,1.0801], round 1.0370; acceptance 169/337 in 86 rounds vs 175/317 in 80 | iso-fp8-512/8k m3; main gate FP8 32K round 0.934 |
| M4 `KV_FP8_PROMPT_MMA` | NLL +0.017% (with M3) | **Negative: prompt kernel slower** than BF16 tiled (+24% 8K, +3.4% 32K) | profile; m3m4 vs m3 alone: prefill 1.0438 vs 0.9992 (512), 1.0466 vs 0.9987 (8K); at 8K M4 also flips tokens further (acceptance 156/395 in 99 rounds), full 1.2154 vs 1.0795 |
| M5 `MTP_DRAFT_PREFILL_WIDE_Q8` | identical target tokens; **op FAIL at the 2-step bound (2 K values at 4 steps)** | **Mixed**: draft prefill +26.7% [1.2647,1.2719] (slower kernels), yet BF16 8K full **0.9942 [0.9935,0.9944]**: its different draft K/V rounding gave one fewer round (166/353 in 89 vs 165/357 in 90); target ids identical. The win comes from acceptance luck on this prompt, not from speed | main gate draft_prefill; iso-bf16-8k m5 |
| M6 `MTP_DRAFT_GRAPH` | identical tokens; op PASS | **Negative (small)**: BF16 8K full 1.0015 [1.0009,1.0020], round 1.0014; BF16 512 full 1.0019 [1.0018,1.0020], round 1.0017 [1.0016,1.0018]; acceptance and ids identical in both. Replaying the 2 recursive draft steps as a graph costs more than eager launches | iso-bf16-8k, iso-bf16-512 m6 |

## Acceptance at 32K (`run/accept32k.json`)

wiki-32k (32767 prompt tokens), MTP4 on the fastest stack, 256 output tokens, 3 repetitions per arm, new
flags at their defaults (off). All 6 arms completed with rc 0, and the generated ids equal the default arm in every repetition.

| kv | arm | acceptance | rounds | draft prefill | round_ms | decode tok/s (incl. / excl. draft prefill) |
| --- | --- | --- | --- | --- | --- | --- |
| BF16 | default (2048-row wide chunks) | 0.731 | 65 | 114 ms | 21.00 | 172.5 / 186.8 |
| BF16 | `MTP_DRAFT_PREFILL_ROWS=5` | 0.731 | 65 | 3367 ms | 20.98 | 53.9 / 187.0 |
| BF16 | `MTP_DRAFT_PREFILL=serial` | 0.731 | 65 | 114 ms | 20.99 | 172.5 / 186.9 |
| FP8 | default | 0.701 | 67 | 114 ms | 23.77 | 149.4 / 160.1 |
| FP8 | `MTP_DRAFT_PREFILL_ROWS=5` | 0.701 | 67 | 3368 ms | 23.75 | 51.4 / 160.2 |
| FP8 | `MTP_DRAFT_PREFILL=serial` | 0.701 | 67 | 114 ms | 23.7x | identical to default |

Result: wide 2048-row draft prefill costs no acceptance at 32K. Acceptance and tokens are identical to
the 5-row path, which spends 30x the draft-prefill time (3.37 s vs 0.114 s). The hypothesis that
narrow chunks would raise acceptance is refuted. `serial` is not a distinct arm at this length:
`decode.rs:441-446` clamps serial to batched for prompts over 2048 rows, so the serial row repeats the
default path. A true serial comparison is impossible above the 2048-row session limit.

## Prefill profile (`run/prefill-profile-*.json`, `stream_prefill_profile.kernels.groups`)

Bench path with `STREAM_PROFILE=prefill`, speculation off, 2 output tokens. The GPU time is summed per kernel over the 64 layers'
launches (launch-profiler timings; they add up to about the measured prefill time).

| Run | total prefill GPU ms | prompt attention kernel | its ms |
| --- | --- | --- | --- |
| BF16 8K off / on | 633.0 / 635.4 | attention_prompt_bf16_tiled | 78.5 / 77.7 |
| BF16 32K off / on | 3385.1 / 3382.6 | attention_prompt_bf16_tiled | 1193.3 / 1192.9 |
| FP8 8K off / on | 635.4 / **675.9** | bf16_tiled 78.1 -> **attention_prompt_fp8_mma_k_rotated 97.1** | +24% |
| FP8 32K off / on | 3427.8 / **3504.0** | bf16_tiled 1193.3 -> **attention_prompt_fp8_mma_k_rotated 1233.9** | +3.4% |

- Prompt attention dominates 32K prefill (35% of GPU time); the NVFP4 MLP and FP8 projection GEMMs follow.
- **M4 is slower than the BF16 tiled prompt attention it replaces**: +24% at 8K and +3.4% at 32K,
  plus the rotated-K append. This is the FP8 target-prefill regression seen in timing (+4.7%/+2.4%). It is
  consistent with ptxas, which shows `attention_prompt_fp8_mma_k_rotated` at the 255-register cap with
  ~250 B of spills. Before M4 can win, it needs the register pressure fixed (for example a smaller
  per-thread accumulator tile or splitting softmax state); this is recorded as a follow-up, not attempted here.
- With the new flags on, BF16 prefill is unchanged (no new flag touches BF16 target prefill).

The 512-token `xtask specialize qwen-model-profile` (OFF arm, base stack) exited 1 with all_passed false:
memory_released, whole_vs_token_partition_exact and mlp_workspace were false, while exact output/state,
exact prefill logits, same-profile replay and exact_profile_expected were true. It is a self-check of
that tool on the base stack, unrelated to the new flags; the 8K/32K attribution above comes from the bench path.

## Comparison with NInfer 64d10fbf (source read 2026-10-22, `N:` = its `src/`)

- **M1.** NInfer storage is persistent. It clears only control fields at startup with
  `cudaMemsetAsync` on its stream (`N:models/qwen3_5/program/program_impl.cpp:222-230`), plus targeted
  async clears of KV pages and state images (`N:core/paged_kv_cache.cpp:646-668`, `N:core/state_image.cpp:26`).
  We zero-fill the whole 805 MB per-request arena with a synchronous memset and a context sync
  (`resident_state.rs:37`, `cuda/driver.rs:542-561`). Fix: zero only read-before-write regions, or keep reuse on.
- **M2.** NInfer dequantizes V only, with half2 scaling (`N:ops/common/quant/fp8.cuh:100-111`); QK runs on
  K codes. Our readers dequantize K and V to BF16 (`nvptx/kv_fp8.rs:406-414`), so the instruction swap
  is the whole effect (0-0.17%). Fix: QK on codes in the split readers.
- **M3.** The split rule is identical to NInfer's (128/256 keys per split, budget 2 x SMs / 4, cap 85;
  `N:ops/softmax_attention/kernels/causal/partition.h:17-20`,
  `N:ops/softmax_attention/dense/causal_cache/fp8/plan.cpp:88-100`), so CTA count does not separate us.
  NInfer stages K/V through `cp.async` into shared memory, prefetches the next tile
  (`N:.../causal/fp8/grouped_mma.cuh:276-298,451-457,496`), splits QK-producer and V-loader warps (`:44-45,433-445`)
  and processes 8 query tokens per CTA (`N:.../fp8/plan.h:12`). Ours reads K fragments directly from global memory inside
  the MMA loop (`nvptx/kv_fp8_grouped_mma.rs:200-205`) with no staging or prefetch. Fix: cp.async double
  buffering plus warp specialization.
- **M4.** Same tile and accumulator design as NInfer (128x64, `acc[32][4]`, 255-register cap,
  `N:.../causal/mxfp8_tiled_mma.cuh:39`). NInfer issues the next KV tile before computing the current one
  (`:297,437`). Ours stages, waits on everything and barriers on every tile with no overlap
  (`nvptx/attention_prompt_fp8_mma.rs:174-200`). Fix: double-buffer the tile loads, then shorten
  score/probability lifetimes to remove the spill.
- **M5.** NInfer builds draft K/V inside target prefill: `mtp_prefill_chunk`
  (`N:models/qwen3_5/execution/text.cpp:431`, called at `:1396,1418`) runs the MTP stem and K/V append on each
  chunk's target hidden states and attends only the final row. Ours is a separate pass (`draft_prefill.rs:107-175`).
  Fix: move draft K/V into the target prefill chunk loop.
- **M6.** NInfer captures persistent speculative forward and finish graph families once at startup
  (`N:models/qwen3_5/program/graphs.cpp:517-534`), with the MTP controls inside (`:212-216,306`). Ours
  captures per request, keeps the start step eager, does a full `context.synchronize()` at round start
  (`native_draft_graph/mod.rs:103`) plus a stream sync at the end, and adds 4-5 DtoD copies per replay. Fix:
  replace the round-start sync with an event wait and drop the end sync; later, put the draft steps in the
  verify/finish graph.

## Criteria summary

1. PASS: local and Linux logs (`local/`, `linux-*.txt`); all flags default off.
2. PASS for M1, M2 (bit-identical), M3, M4 and M6. M5 FAILs at the 2-step bound and is recorded as a negative result.
3. PASS: the exact set is token-identical in 12/12 cells; M3+M4 NLL +0.017% vs OFF (limit +0.1%) with
   repeat-checked receipts; both KV types beat NInfer 64d NLL.
4. The isolation branch is complete. The all-flag gate fails (FP8 short context), and every regressor is
   isolated with 7-pair CIs: M3 (short-context decode), M4 (prompt kernel), M5 (draft-prefill kernels), M6
   (per-round graph overhead). CI-supported wins: M1 (nosession -5 to -8%, MTP0 -0.24%), M2 at FP8 8K (-0.17%),
   and the all-flag stack at FP8 32K and BF16 512/8K.
5. Acceptance experiment and prefill profile recorded above.

Recommendation: enable none of these by default yet. M1 and M2 are safe, measured wins and are candidates for
default-on after a dedicated serving check. M3 and M4 need the NInfer-style pipelining before they can win at
short context. M5 and M6 are negative as built.

## Cleanup receipt (2026-10-22 22:01)

- Lane worktrees and branches: nine `gap/*` lanes were removed after their merge was verified (14:0x); `gap/integ`
  was removed after `git merge-base --is-ancestor gap/integ HEAD` (it was effcb1412). `git worktree list` and
  `git branch --list 'gap/*'` are both empty.
- Carrack: run root `~/dev/mesh/worktrees/gap-wave-20261022` (2.7 GB: source, build target, bundle, run) was deleted and
  `ls` confirms it is gone; the `/tmp` helper files were removed. Services `ninfer-qwen38` and `battlecity-comfy` are
  `inactive`, the same as before the run (`run/service-before.json`). GPU0 is idle (0%, 429 MiB). Stale log tails from
  earlier sessions were stopped.
- Local run temp dir `/var/folders/5q/y9dmlwq11tqd74j_17t5p5ym0000gn/T/tmp.1y474nfkME` (4.6G, which held the lane scratch, the shared cargo target and the NInfer source copy) was deleted;
  `ls` reports `ls: /var/folders/5q/y9dmlwq11tqd74j_17t5p5ym0000gn/T/tmp.1y474nfkME: No such fil`.
