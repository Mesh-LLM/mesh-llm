# FP8 prompt attention split loop (C2 gap #2), 2026-11-05

Current default (2026-12-01): split on the FP8 vio path when `past + rows >= 2048`.
The Carrack racecheck gate passed on generation-distinct cases and both controls.
The split producer was faster in all eight measured chunks of a 16,384-token
prompt. See `.omo/notes/ninfer-speed-20261130/PORTS-2-FP8-SPLITLOOP-PROMOTE.md`.
The original opt-in qualification follows.
Selector: `MESH_SPECIALIZE_PREFILL_ATTN_SPLIT_LOOP=off|on` (read once; other values rejected; `on` fails unless vio resolved).
Entry: `attention_prompt_fp8_mma_v3_k_rotated_vio_split`. Review: `.omo/notes/fp8-prompt-attention-split-loop-review.md`; patch `.omo/notes/fp8-prompt-attention-split-loop.patch`.
Base: HEAD 6549ee737a plus working-tree changes. Device for the GPU gates: Carrack RTX 5090 sm_120a.

## Change
vio's single key-block loop with a CTA-uniform full-tile predicate becomes `while kb < full { step::<true> }` then
`while kb < stop { step::<false> }` (`full` hoisted once). Same tiles, order, barriers, cp.async and FP ops, so EXACT by
construction (argued in the review; confirmed byte-exact on the GPU, see below). Hypothesis: the single loop's join forces register
reconciliation (MOV 87 vs NInfer 22, IADD 41 vs 22 in the static hot loop; ncu IPC 0.72 vs 0.89 on the v3 entry).

## MEASURED (CPU only, no GPU)
- ptxas sm_120a (Carrack, ptxas from /opt/cuda), input combined-gates-v2 PTX sha256
  `57508fa46183cfb029b9118ae77adbb442b2bf6edb63190f49b62fc84bf8ade0`: `..._vio` and `..._vio_split` both 255 registers, 0 stack, 0 spill.
- SASS diff (`split-loop-sass-v1`), full-tile loop body: vio 1518 instr, MOV 88, IADD 41, LOP3 24 -> split 930 instr, MOV 12, IADD 19, LOP3 10.
  QMMA 64, HMMA 128, LDSM 104 equal in both.
  Static instruction counts of one loop body only; they are not executed-instruction counts or timing.
- Host tests (mesh-specialize, split loop module): 5 pass, including the hoisted boundary reproducing vio's per-tile predicate.

## MEASURED on GPU (Carrack RTX 5090, GPU-80ded6bd, driver API 13040; correctness only, no timing)
- `prefill-attn-split-loop-check`, gates-v2 xtask 7ea91102 / PTX 57508fa4: exit 0, all_passed, 28 cases, 0 failed. EXACT vs vio
  (byte-exact work/output/raw per split) plus sampled rows against an independent FP64 oracle. GPU0 apps empty before and after.
  Evidence root `combined-optin-operator-checks-polaris-20261105-v1`.
- compute-sanitizer 2026.3.0, gates-v3 xtask 49ad0080 / PTX 0e7b9336, root `combined-optin-sanitizer-polaris-20261105-v1`:
  memcheck, synccheck and initcheck exit 0, all_passed, `ERROR SUMMARY: 0 errors`. racecheck TIMED OUT (exit 124) at the
  3600 s limit with no summary; that run is retained as a failure, not a pass.
- racecheck rerun, same xtask/PTX and the same full 28 cases with a 14400 s limit, root `split-loop-racecheck-polaris-20261105-v2`:
  exit 0, all_passed, `RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)` after 7805 s; GPU0 apps empty before and after.
- ptxas sm_120a on gates-v3: `_vio` and `_vio_split` both 255 registers, 0 stack, 0 spill.

## PENDING (nothing below is claimed)
- ncu chunk-0 producer duration (falsifier: <= 480 us, now 570.7 us on the v3 entry).
- 7-pair FP8 A/B at pg19-8k and 32767 tokens with identical IDs (falsifier: ours/NInfer prefill ratio < 1).
- No speedup is claimed. Static SASS shrinking does not establish faster execution.

## Limitations / rule
The SASS result supports the register-reconciliation hypothesis only; it was measured on the combined-gates-v2 PTX, not a promoted build.
Do not flip the default without the GPU exactness and 7-pair evidence.
