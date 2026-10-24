# NVFP4 verify down v2 (R6b), 2026-10-24

GPU NOT RUN. No timing below is measured by this lane; the ms numbers come from
`evidence/stage3-20261024/round-attribution.md` (main repo).

## Flag

`MESH_SPECIALIZE_NVFP4_VERIFY_DOWN_V2=off|on`, default off, read once (OnceLock), invalid values
fail startup. `on` requires `MESH_SPECIALIZE_VERIFY_DOWN_ADD=on` (and the ninfer verify schedule);
otherwise startup fails. Off leaves every launch, argument, kernel name and grid unchanged.
Class: **EXACT** versus `nvfp4_verify_down_add` (bitwise), by construction below.

## Gap and byte accounting

Per launch: codes 5120 x 17408 / 2 = 44,564,480 B; swizzled scales 5120 x 1088 = 5,570,560 B;
total 50,135,040 B (activation 5 x 17408 x 2 = 174 KB and residual are L2-resident, ignored).
56 launches/round = 64 layers minus the 8 FP8 MLP layers 56-63 (ninfer-op-dispatch-e31bc99.md:47).
Ours 2.579 ms / 56 = 46.1 us -> 1.09 TB/s. NInfer 2.067 ms / 56 = 36.9 us -> 1.36 TB/s
(RTX 5090 peak about 1.79 TB/s). Gap 9.2 us per launch.

## What actually differs

The existing kernel already matches NInfer's SIMT schedule for T2..T5: grid n/8, 128 threads, 2 rows
per warp, 16 values per lane, one chain, token-packed activations, direct scales
(n5120_k17408.cu:12-34, nvfp4_template_launch.cuh:46-58 blocks = rows/kBlockRows). Compute order is the same.
The difference is the CTA-to-row map. NInfer's `nvfp4_a16_parent_row` (nvfp4_a16_gemv.cuh:213-221)
maps flat row f to physical row (f/128)*128 + ((f&127)>>2) + (f&3)*32. In the M128x4 layout a 16 B
segment holds rows {r, r+32, r+64, r+96} (swizzled_scale_offset: row%32*16 + (row%128)/32*4 + group%4).
- Ours: a CTA owns 8 consecutive physical rows -> 8 different 16 B segments per scale tile, using 4 B
  (one lane group) of each: 25% of each fetched 32 B sector per phase.
- NInfer: a CTA owns rows {r, r+1} x {+0,+32,+64,+96} -> 2 adjacent 16 B segments = one full 32 B sector per tile.
The scale stream is 11% of the bytes but is gathered one byte per lane, so the sector waste costs far more
than its byte share. Codes are unchanged (row stride 8704 B either way).
The second change: hardware E2M1x2 decode (decode_nvfp4_e2m1x2, common/quant/nvfp4.cuh:13) instead of
the control's 8-way select, cutting the per-phase ALU/branch work (PTX body 3801 vs 4657 lines). All E2M1
values and E2M1 x scale products are exact in FP32, so results stay bit-identical.

## Kernel

`nvfp4_verify_down_add_v2` (kernels/nvptx/a16_verify/down_add_v2.rs), same parameters as the control,
grid n/8, block 128, no shared memory, T2..T5. Requires n % 128 == 0 (host: `verify_down_v2::grid`;
5120 qualifies; otherwise the control kernel launches). Residual add and BF16 rounding unchanged:
bf16(total + residual); alias of output and residual stays legal. PTX: .local count 0 for both kernels;
ptxas registers not measured (virtual %r 1553 vs 2061 in the control).

## Host

Launch site: `verify_schedule/epilogues.rs::verify_down_add` picks the v2 function instead of the
control when selected and admitted; dispatch counter `down_v2` in the run report.

## Expected effect (hypothesis)

Matching NInfer's 1.36 TB/s would remove up to 0.45 ms/round (8K) / 0.51 ms/round (32K). The sector
argument explains the direction; the size is unmeasured. If the gap is partly code-load issue rate, the
saving will be smaller. This lane does not touch prefill; there is no 32K prefill saving.

## Check

`xtask specialize nvfp4-verify-down-v2-check --ptx PATH --device ORDINAL --output NEW_FILE`
(pattern of prefill-small-kernels-check). Rows 1..5, K=17408, n in {128, 384, 5120}, random signed inputs,
bitwise compare against the existing kernel, FP64 oracle bound, poisoned guard words, repeated launches,
and register/shared/local resources for both kernels. Host tests cover the selector, process-fixed
failure, grid geometry and the compare logic.

## Limits

GPU NOT RUN: no bit-exactness proof on hardware, no ptxas/driver register or spill data, no timing.
If hardware E2M1 decode differs from the select table on some code (it should not), the check reports
bit mismatches and the class would become CHANGED.
