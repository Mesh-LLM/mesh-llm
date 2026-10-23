# Fix-wave qualification: closing the NInfer 64d gaps (2026-10-23)

Status: COMPLETE. Main batch 2026-10-22 23:42 to 2026-10-23 04:01; F1b/F4b follow-up 04:04 to 06:34.

Successor of `gap-wave-qualification-20261022.md`. That finding's "Comparison with NInfer" section named
one structural gap per flag. This wave dispatched one lane per gap (F1-F5), integrated them at
`6fa24091f`, added follow-ups F1b (`6c36f1518`) and F4b (`328e0b6a2`, check fix `6c0632820`), all fast-forwarded
onto `codex/issue-1393-feasibility`, and qualified them in one GPU-lock
session on Carrack (RTX PRO 6000 Blackwell, sm_120a). Every flag stays default off.

| Lane | Flag | Gap closed (NInfer source) | Lane commit |
|---|---|---|---|
| F1 | `KV_FP8_GROUPED` (revised M3) | cp.async K/V staging into swizzled shared memory, next-tile prefetch overlapping PV, QK-producer / V-loader warps (`N:ops/softmax_attention/kernels/causal/fp8/grouped_mma.cuh:276-298,433-457`) | `6b4902c02` |
| F2 | `KV_FP8_PROMPT_MMA` (revised M4) | next KV tile issued after the V convert, waited at loop end; probabilities packed in place (`N:.../causal/mxfp8_tiled_mma.cuh:220-231,294-297,437`) | `8cbbb0b30` |
| F3 | `MTP_DRAFT_PREFILL_FUSED` (new, replaces M5) | draft K/V built inside the target prefill chunk loop (`N:models/qwen3_5/execution/text.cpp:431-555`, called at `:1396,1418`) | `f5457ecd9` |
| F4 | `MTP_DRAFT_GRAPH` (revised M6) | round-start `cuCtxSynchronize` and round-end `cuStreamSynchronize` replaced by two CUDA events; explicit host waits per round 3 -> 1 | `82f14e967` |
| F5 | `SESSION_ZERO=selective` (new mode) | zero only the 96 recurrent/conv regions (153,944,064 of 643,850,496 target bytes, draft 0 B), as NInfer clears only targeted state (`N:models/qwen3_5/program/program_impl.cpp:222-230`) | `7bc02058f` |

Evidence: `../evidence/fix-wave-20261023/`.

## Criterion 1: integration and local checks

At `6fa24091f` (`evidence/fix-wave-20261023/local/`): `cargo fmt --all --check`, mesh-specialize clippy
host and `x86_64-unknown-linux-gnu`, native xtask clippy, 931 lib tests and the NVPTX build all exit 0.
PTX scan (`local/shared-scan.txt`): every module-scope `.shared` name is declared once, including F1's
`kv_fp8_grouped_tiles[46592]`; no function body declares a name twice.

## Criterion 2: ptxas and operator checks (Carrack)

ptxas: 0 errors.

| Kernel | Gap wave | Fix wave |
|---|---|---|
| `fp8_kv_grouped_mma_kernel[_position]` (F1) | 165 regs, 25,728 B static smem, no spill | 184 regs, 47,104 B smem, no spill |
| `attention_prompt_fp8_mma_k_rotated` (F2) | 255 regs, 260 B spill stores / 244 B loads / 232 B stack | 255 regs, 64 B stores / 56 B loads / 32 B stack |

F2 cut the spill by 75% but did not remove it.

| Op check | Reference | Result |
|---|---|---|
| `kv-fp8-grouped-check` (F1) | host FP64 attention on the dequantized unrotated cache | PASS |
| `kv-fp8-prompt-mma-check` (F2) | host FP64 on the inverse-H256 dequantized cache; edge and stride rows | PASS |
| `mtp-draft-prefill-fused-check` (F3) | the original separate KV pass; live K/V bytes, 11 prompt lengths x 3 chunk widths | PASS, bitwise |
| `mtp-draft-graph-check` (F4) | eager draft steps, 8 rounds | PASS, bitwise |
| `session-zero-check` (F5) | expected byte image of a 0xAB-poisoned arena | PASS |
| `session-zero-model-check` bf16 and fp8 (F5) | full host zero; poison 0xAB and 0xFF, prefill 1/17/65, 3 decode steps, request reset; target and draft logits, hidden, tokens, cursors, all live state bytes | PASS, bitwise (6 trials each) |

## Criterion 3a: identity and quality (batch, 23:42-00:31)

Identity (`run/identity.json`, 2 reps per arm, every run repeat-stable): the exact set (F3+F4+F5) is
token-identical in all 11 cells (BF16 and FP8, MTP1 and MTP4, 512/8K/32K). With F1+F2 also on, BF16 is
identical and FP8 first diverges at tokens 8 / 13 / 138, the same indices as the gap wave's M3/M4.

Quality (`run/cmp-fp8-verify.json`, verify mode, c512 s256, 49,148 tokens): FP8 with all flags vs OFF
NLL +0.0170% (limit +0.1%), top-1 agreement 0.9773, all domain and tail gates PASS, repeat-stable.
Candidate NLL 1.61490 vs NInfer 64d 1.62086 (-0.0060 nats, 0.37% lower). The NLL increase equals the gap
wave's to every printed digit (0.000170279), so the F1/F2 restructuring kept the arithmetic identical.
BF16 has no CHANGED flag, so no BF16 comparison ran; BF16 identity covers it.

## Criterion 3b: per-flag paired timing (7 AB/BA pairs, log-ratio t 95% CI, ON/OFF)

`run/iso-*/isolation.json` via `iso.py` (fresh process per run, MTP4, 256 output tokens, session reuse on).
"Before" is the gap-wave ratio of the flag each lane revises at the same cell
(`../evidence/gap-wave-20261022/isolation/`).

### F1 / F2 (FP8)

| Cell:arm | Full request | Target prefill | MTP round | Before (full request) |
|---|---|---|---|---|
| 512:F1 | 1.0707 [1.0705, 1.0708] | 0.9998 | 1.0198 | M3 1.1593 |
| 512:F1+F2 | 1.0689 [1.0416, 1.1403] | 1.0412 | 1.0169 | M3+M4 1.1561 |
| 8K:F1 | 1.0138 [1.0025, 1.0191] | 0.9993 | 0.9493 | M3 1.0795 |
| 8K:F1+F2 | 1.1347 [1.1218, 1.1405] | 1.0309 | 0.9543 | M3+M4 1.2154 |
| 32K:F1 | **0.9373 [0.9275, 0.9608]** | 0.9998 | **0.8223** | none isolated (gap-wave all-flag 32K gate: 0.9922, round 0.9339) |
| 32K:F1+F2 | **0.9240 [0.9231, 0.9250]** | **0.9795** | **0.8215** | none isolated |

A single prompt's full-request ratio mixes kernel speed with acceptance: the FP8-code arithmetic changes
the token chain, and on a fixed prompt the round count is deterministic (identical in all 7 reps). Split
by `kernel_vs_acceptance.py` (medians):

| Cell | Arm | Rounds | Accepted | Verify ms/round | Prefill ms | Draft prefill ms | Full request s |
|---|---|---|---|---|---|---|---|
| 32k | off | [67] | [188] | 20.416 | 3444.5 | 114.20 | 5.1577 |
| 32k | f1 | [65] | [190] | 16.223 | 3445.3 | 114.26 | 4.8368 |
| 32k | f1f2 | [65] | [190] | 16.219 | 3376.1 | 115.79 | 4.7681 |
| 512 | off | [76] | [179] | 15.125 | 44.0 | 2.40 | 1.4061 |
| 512 | f1 | [80] | [175] | 15.462 | 43.9 | 2.40 | 1.5052 |
| 512 | f1f2 | [80] | [175] | 15.436 | 45.8 | 2.40 | 1.5030 |
| 8k | off | [80] | [175] | 16.598 | 644.2 | 29.43 | 2.2373 |
| 8k | f1 | [86] | [169] | 15.633 | 643.8 | 29.41 | 2.2694 |
| 8k | f1f2 | [99] | [156] | 15.667 | 664.1 | 29.61 | 2.5393 |

Kernel verdict. F1's verify round goes from +2.2% at 512 to -5.8% at 8K and -20.5% at 32K. M3's isolated
round was +10.7% (512) and +3.7% (8K); the gap wave had no isolated 32K cell, and its all-flag 32K gate
round (M2+M3+M4 and the rest on) was 0.9339. The F2 prompt path goes from +4.1% target prefill at 512 and
+3.1% at 8K to -2.0% at 32K; M4's isolated prefill was +4.4% (512) and +4.7% (8K), and its kernel was +3.4%
at 32K in the gap-wave prefill profile. The 512 and 8K full-request losses are acceptance: 4 extra rounds at 512 and
6 (F1) or 19 (F1+F2) at 8K on these prompts. The gap wave's M3+M4 at 8K had the identical 99 rounds and
156 accepted tokens, so this acceptance shift belongs to the FP8 MMA attention arithmetic, not to the
F1/F2 pipelining.

### F3 / F4 (BF16)

| Cell:arm | Full request | Target prefill | Draft prefill | MTP round | Before (full request) |
|---|---|---|---|---|---|
| 512:F3 | 0.9998 [0.9995, 1.0003] | 1.0405 | **0.2649** | 0.9999 | M5 had no 512 cell |
| 512:F4 | 1.0020 [1.0017, 1.0023] | 1.0094 | 1.0038 | 1.0017 | M6 1.0019 [1.0018, 1.0020] |
| 8K:F3 | 0.9998 [0.9994, 1.0002] | 1.0442 | **0.0237** | 1.0000 | M5 0.9942 (one fewer round, acceptance) |
| 8K:F4 | 1.0016 [1.0013, 1.0019] | 1.0022 | 0.9983 | 1.0016 | M6 1.0015 [1.0009, 1.0020] |
| 32K:F3 | 1.0001 [0.9997, 1.0007] | 1.0335 | **0.0068** | 1.0000 | M5 had no isolated 32K cell |
| 32K:F4 | 1.0007 [1.0000, 1.0016] | 1.0005 | 1.0001 | 1.0008 | M6 had no isolated 32K cell |

Acceptance and rounds are identical in every F3 and F4 pair (78 rounds / 177 accepted at 512, 90 / 165
at 8K, 65 / 190 at 32K), as EXACT flags require.

**F3 is correct and neutral.** It moves the bulk draft K/V work inside the target prefill loop exactly as
NInfer's `mtp_prefill_chunk` does: separate draft prefill drops to 26% (512) and 2.4% (8K) of its old
cost, and target prefill grows by the same amount (OFF 640.3 + 29.45 ms vs F3 668.8 + 0.70 ms at 8K).
NInfer gains nothing from overlap either: `mtp_prefill_chunk` runs on the single context stream
(`N:models/qwen3_5/execution/text.cpp:465`), and its bulk path is the stem, one fused K+V
`linear_pair` (`N:models/qwen3_5/execution/mtp.cpp:81-87`), key norm, RoPE and append. Our KV-only
path already has the same shape: stem, one fused pair projection
(`project_resident_q8_slice_pair`, `src/kernels/cuda/resident_native_mtp_forward/execution/wide_kv.rs:79-87`),
`prepare_key`, `append_kv`. So any remaining difference is per-kernel efficiency (likely the stem FC over
all prompt rows), which needs a kernel profile to locate. The prize is small: draft prefill is 1.2% of the
8K and 2.2% of the 32K request.

**F4 is a negative result.** Event ordering removed both explicit round syncs and changed nothing:
+0.20% (512) and +0.16% (8K), equal to M6 within the CIs. The syncs were not the cost. The graph path
loses about 35 us per round to the ~14 small driver calls around its two launches (11 DtoD copies,
positions upload, seed copy), which F4b addresses below.

### F5 (session zero)

Arms per cell: OFF = `SESSION_ZERO=host` (default), F5 = `selective`, M1 = `device` (whole-arena
`cuMemsetD8_v2`). No-session cells set `MTP_SESSION_REUSE=off` on both arms so every request builds its arena.

| Cell:arm | Full request | Target prefill |
|---|---|---|
| no-session 512:F5 | **0.9938 [0.9933, 0.9941]** | 0.9987 |
| no-session 512:M1 | **0.9941 [0.9931, 0.9944]** | 0.9988 |
| no-session 8K:F5 | **0.9892 [0.9839, 1.0020]** | 1.0077 [1.0068, 1.0089] |
| no-session 8K:M1 | **0.9892 [0.9890, 0.9895]** | 1.0075 [1.0069, 1.0080] |
| MTP0 512:F5 | 0.9976 [0.9959, 1.0013] | 0.9988 [0.9983, 0.9996] |
| MTP0 512:M1 | 0.9975 [0.9970, 0.9977] | 1.0011 [1.0009, 1.0012] |

**F5 is exact and equal to device zeroing, no faster.** Both device modes beat the host zero (-0.6% no-session
512, -1.1% no-session 8K, -0.24% MTP0 512; M1 reproduces the gap wave's MTP0 0.9976 exactly). Zeroing only
the 96 recurrent/conv regions (154 MB) instead of the whole 805 MB arena is not measurably faster: a device
memset of that size is cheap next to the context synchronize that follows it. The cost NInfer avoids is the
host-side zero, which `SESSION_ZERO=device` (M1) already removes. Keep `selective` only as the documented
read-before-write map; it adds no speed.

Selective vs device, paired directly: 0.9999 [0.9996, 1.0002] at no-session 512, 0.9999 [0.9944, 1.0131] at no-session 8K.

## Follow-up lanes F1b and F4b (one small Carrack run, `../evidence/fix-wave-f1b-20261023/`)

The batch showed where F1 and F4 still differ from NInfer, so two targeted lanes followed:

- **F1b** (`6c36f1518`, `KV_FP8_GROUPED` revised again): NInfer's grouped warp configuration
  (`N:ops/softmax_attention/dense/causal_cache/fp8/instances.h:8-16`, `N:.../kernels/causal/fp8/schedule.cuh:7-18`):
  8 warps (256 threads) instead of 4, one QK-producer warp and seven V loaders at M=1 (two and six for
  verify), all eight warps owning disjoint PV channels, key tile 32 (decode) / 64 (verify), and
  `.maxntid 256` / `.minnctapersm 2|1` injected into the four grouped entries before JIT.
- **F4b** (`328e0b6a2`, plus check fix `6c0632820`): the recursive draft copies captured inside the graph and
  both draft steps in one launch; driver submissions per count-4 round 20 -> 8, graph launches 2 -> 1.

ptxas at the injected bounds: 0 errors.

| Entry | Registers | Spill stores / loads | Stack |
|---|---|---|---|
| `fp8_kv_grouped_mma_decode[_position]` (1 row, 2 CTAs/SM) | 128 (cap) | 88 / 88 B | 88 B |
| `fp8_kv_grouped_mma_kernel[_position]` (2..5 rows, 1 CTA/SM) | 255 | 248 / 268 B | 248 B |
| F1 4-warp kernel, for comparison | 184 | none | none |

Op checks: F1b `kv-fp8-grouped-check` PASS (the 64-key verify tile is CHANGED arithmetic and stays inside the
unchanged FP64 tolerances); F2 `kv-fp8-prompt-mma-check` PASS. The first F4b `mtp-draft-graph-check` failed in
the new single-launch suite before comparing anything (`state region extent mismatch: mtp.attention.k`:
`read_region` requires the full region, the check reads only the live prefix); fixed in `6c0632820` with the
bounds-checked `read_region_at`. The rerun (`run/op-mtp_draft_graph-rerun.json`) PASSes: the original suite's 8 count-4 rounds have
equal tokens and seed hidden in every round (2 captures, 16 replays), and the single-launch suite's 24 mixed
rounds (counts 4, 2, 3) all pass, comparing tokens, final hidden and every live K/V byte with zero tolerance.

Quality, FP8 with F1b+F2 vs OFF (`run/cmp-fp8-verify.json`): NLL **-0.0020%** (F1: +0.0170%), top-1 0.9783,
all gates PASS, repeat-stable; mean NLL 1.61460 vs NInfer 64d 1.62086 (-0.0063 nats).

F1b timing (7 AB/BA pairs, ON/OFF; acceptance as rounds / accepted tokens):

| Cell:arm | Full request | MTP round | Target prefill | Acceptance (OFF) | F1 full request | M3 / M3+M4 |
|---|---|---|---|---|---|---|
| FP8 512:F1b | **1.0119 [1.0117, 1.0125]** | 1.0124 | 1.0001 | 76 / 179 (76 / 179) | 1.0707 | 1.1593 |
| FP8 512:F1b+F2 | 1.0540 [1.0538, 1.0544] | 1.0148 | 1.0403 | 79 / 176 | 1.0689 | 1.1561 |
| FP8 8K:F1b | 1.0366 [1.0174, 1.0621] | 0.9462 | 0.9990 | 89 / 166 (80 / 175) | 1.0138 | 1.0795 |
| FP8 8K:F1b+F2 | 0.9565 [0.9426, 0.9623] | 0.9481 | 1.0313 | 78 / 177 | 1.1347 | 1.2154 |
| FP8 32K:F1b | **0.9438 [0.9429, 0.9446]** | 0.8440 | 0.9995 | 65 / 190 (67 / 188) | 0.9373 | none isolated |
| FP8 32K:F1b+F2 | **0.9300 [0.9295, 0.9308]** | 0.8429 | 0.9789 | 65 / 190 | 0.9240 | none isolated |

At 512 the eight-warp layout cuts the short-context penalty from +15.9% (M3) and +7.1% (F1) to +1.2%, and
keeps OFF's acceptance exactly (F1 lost four rounds), matching its lower NLL shift.

## Verdicts and remaining gaps to NInfer

All flags stay default off.

| Flag | Correctness | Speed verdict | Remaining gap to NInfer |
|---|---|---|---|
| `KV_FP8_GROUPED` (F1, then F1b) | CHANGED, NLL -0.002% (F1b) / +0.017% (F1), better than NInfer 64d | **Win at long context, near parity at short.** F1b round: +1.2% (512), -5.4% (8K), -15.6% (32K); F1 was -20.5% at 32K | F1b's verify entry spills (255 regs, ~250 B), costing ~3% per round at 32K against F1. Next: trim verify live state to fit without spilling, as NInfer's verify instance does at the same 8-warp shape |
| `KV_FP8_PROMPT_MMA` (F2) | CHANGED, inside +0.1% with F1/F1b | **Win at 32K only**: prefill -2.0% at 32K, +3% to +4% at 512/8K | 64 B spill left; NInfer double-buffers K/V where our 99 KB smem budget forces single buffering |
| `MTP_DRAFT_PREFILL_FUSED` (F3) | EXACT (op bitwise; identity 11/11) | **Neutral** (1.0001 to 0.9998) | Structure now matches `mtp_prefill_chunk`; any gap is per-kernel (stem FC over all rows), worth at most 1-2% of a request; profile before further work |
| `MTP_DRAFT_GRAPH` (F4, then F4b) | EXACT (op bitwise) | F4: **negative** (+0.16% to +0.20%, = M6). F4b: **negative**, exact (7/7 pairs token-identical): BF16 512 full 1.0021 [1.0019, 1.0025], round 1.0021 (1.0017 to 1.0021 round); BF16 8K full 1.0012 [1.0006, 1.0016], round 1.0016, 7/7 identical | NInfer keeps the whole round in persistent graph families; F4b moves the copies into one graph launch per round |
| `SESSION_ZERO=selective` (F5) | EXACT (byte + model poison checks, 12 trials) | **Equal to `device` (M1)**: both -0.6% to -1.1% no-session, -0.24% MTP0 | None left in zeroing; selective adds no speed over device |

F4b timing. M6, F4 and F4b cost the same +0.2% at BF16 512 (1.0019, 1.0020, 1.0021) although F4 removed both
explicit round syncs and F4b cut driver submissions per count-4 round from 20 to 8 and graph launches from 2 to 1.
The overhead therefore is not host-side submission: it is in what the captured program executes per step relative
to the eager kernels it replaces (its own staging buffers and program-buffer copies). Matching NInfer's persistent
graph families needs the graph to run the eager path's kernels on the eager buffers, not more launch tuning.

## Criteria summary

1. PASS. Five lanes plus F1b and F4b, each on its own branch with a reviewed handoff, merged without conflicts. At the
   final code HEAD `6c0632820`: fmt, clippy host and Linux, xtask clippy, 933 lib tests and the NVPTX build exit 0;
   no duplicate `.shared` declaration (`../evidence/fix-wave-20261023/local-final/`).
2. PASS. ptxas 0 errors in both bundles, registers and spills recorded above; every changed kernel passes its op check
   against an independent reference (F4b after its harness fix).
3. PASS. F3, F4, F4b and F5 are target-token identical (identity 11/11 exact-set cells; F4b 14/14 timing pairs; F5
   bitwise poison checks); F1 / F1b with F2 keep FP8 NLL at +0.017% / -0.002% vs OFF, below NInfer 64d. 7-pair timing
   with CIs at every targeted cell: FP8 512/8K/32K (F1, F1b, with F2), BF16 512/8K/32K (F3, F4), BF16 512/8K (F4b),
   no-session 512/8K and MTP0 512 (F5).
4. This finding; evidence `../evidence/fix-wave-20261023/` and `../evidence/fix-wave-f1b-20261023/`; services inactive
   before and after both runs; cleanup receipt below.

## Follow-ups (not done here)

- `KV_FP8_GROUPED`: keep F1b's eight warps but remove the verify entry's spill (255 regs, ~250 B) so 32K matches F1's
  0.822 round; then F1b is the better kernel at every context.
- `KV_FP8_PROMPT_MMA`: wins only at 32K; at 512/8K its prompt kernel is still +3-4% and it shifts acceptance.
- `MTP_DRAFT_GRAPH`: rebuild the graph around the eager kernels and buffers (no program staging copies); launch
  tuning is exhausted.
- `MTP_DRAFT_PREFILL_FUSED`: profile the stem FC over all prompt rows before more work; the prize is 1-2%.
- Default-on candidates after a serving check: `SESSION_ZERO=device` (equal to selective, simpler) and, for long-context
  FP8, `KV_FP8_GROUPED` with `KV_FP8_PROMPT_MMA` (-7.0% to -7.6% full request at 32K).

## Cleanup receipt (2026-10-23 06:37)

- Lane worktrees and branches: the five F1-F5 lanes were removed after review and merge (all clean, all ancestors of
  HEAD; tips 6b4902c02, 8cbbb0b30, f5457ecd9, 82f14e967, 7bc02058f), then `fix/integ` (6fa24091f), `fix/f1b-grouped-warps`
  (6c36f1518) and `fix/f4b-graph-copies` (328e0b6a2) after `git merge-base --is-ancestor`. No `fix/*` branch or lane
  worktree remains.
- Carrack: both roots (`~/dev/mesh/worktrees/fix-wave-20261023`, 1.9 GB, and `fix-wave-f1b-20261023`, 1.9 GB) deleted and
  confirmed gone. Services `ninfer-qwen38` and `battlecity-comfy` inactive, the same as before both runs; GPU0 idle
  (0%, 429 MiB); GPU lock free.
- Local run temp dir (lane worktrees, shared cargo targets, NInfer source copy, harness copies; 3.9G) deleted;
  `ls` reports `ls: /var/folders/5q/y9dmlwq11tqd74j_17t5p5ym0000gn/T/tmp.yqcEK9Am9N: No such file or direc`.
