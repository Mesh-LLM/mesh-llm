# Warp-query FP8 draft decode partial, 2026-11-04

Superseded by [mtp-fp8-warp-query-20261105.md](mtp-fp8-warp-query-20261105.md), which is the measured,
committed version. This pre-build design note is kept as history.

Status: CANDIDATE, **NOT BUILT, GPU NOT RUN**. Selector `MESH_SPECIALIZE_MTP_FP8_WARP_QUERY=off|on`,
default off, class EXACT. `on` requires the FP8 draft KV cache and changes only the native MTP
draft's single-row partial (eager `resident_attention_draft_fp8.rs`, graph
`native_draft_graph/attention.rs`) to `fp8_kv_grouped_mma_decode_warp[_position]`. Rows 2..=5,
the target stream path, the reduce, grids and shared bytes are unchanged.

Gap: VRR 8K FP8 partial 24.826 vs NInfer 14.720 us/call (`verify-round-reattribution-20261030.md`).
`tile.rs::prepare_queries` runs 26 CTA barriers per packed row (8 butterfly stages x 2, 1 publish,
8 max steps, 1 final) for 6 rows: 156 before K/V work. NInfer 2c94555b
`causal/fp8/grouped_mma.cuh:189-219` assigns one warp per row.

Design (differs from both withdrawn attempts in `mtp-operators-20261030.md`): the warp transform
writes only the Q planes and is issued behind the first tile's cp.async; the QK k-loop is
bounded by an opaque `mov.u32` so it stays rolled. Resource evidence: with the loader bounds
(`.minnctapersm 2`, 128 registers) the existing decode entry already spills 88 B
(`.omo/notes/mtpops-gates/ptxas.log`), and the withdrawn warp-query instance 112 B; both kept
the fully unrolled 8x4 QK chain whose 96 loop-invariant shared addresses LLVM hoists above the
key loop. The same opaque bound removed 292 B in verify v2 (`kv-fp8-verify-v2-20261024.md`).
Zero spill here is a hypothesis until ptxas runs.

Exactness: the warp butterfly applies the CTA transform's stages in the same stride order with
the same operands; the abs-maximum of non-negative finite values equals the CTA tree's
integer-bit maximum; scale, `div.rn` and FP8 conversion are unchanged; each QK accumulator sees
the same MMAs in the same k order. Gate: `mtp-fp8-warp-query-check` (bitwise partial words,
BF16 and FP32 versus the existing entry, repeat equality, guards, host FP64 2e-2/2e-3, candidate
local bytes 0) at past 0/31/2047/8191/32767, both ABIs. Two-part P and its PV MMAs are kept, so
part of the 10 us gap may remain (NInfer uses single-plane P, CHANGED).
