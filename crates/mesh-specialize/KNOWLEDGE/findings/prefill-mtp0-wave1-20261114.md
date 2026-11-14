# Prefill/MTP0 wave 1, bit-preserving items (2026-11-14)

Design: `.omo/notes/prefill-mtp0-gap/DESIGN.md` sections G-1, H-1, E-1, E-2.
Base revision 7a1fcb4af plus the uncommitted tree. Host only: macOS arm64 and the aarch64
Linux container (`rust@sha256:809725748b72`), rustc 1.98.0, NVPTX via nightly-2026-09-25.
**No GPU run, no ptxas run, no timing by this worker.** Every item is selector-gated.
Defaults changed after the lead's GPU A/B (see "GPU A/B and default decisions" below):
G-1 and E-1 are now on by default; E-2 stays off.

## G-1 decode attention merge: `attention_split_reduce_bf16_v2`

Selector `MESH_SPECIALIZE_ATTENTION_REDUCE=v1|v2` (unset `v2` since the A/B; was `v1`), read in `SplitAttention::new`
for both the M=1 decode merge and the verify merge. Same ABI, grid `[rows*24]`, block 256.

Why the output bits are identical. In v1, every channel thread runs, per nonempty split
(`sum != 0`, ascending):

    next = max(maximum, m); alpha = sum == 0 ? 0 : ex2(LOG2E*(maximum-next));
    beta = ex2(LOG2E*(m-next)); acc = acc*alpha + a*beta; sum = sum*alpha + d*beta;
    maximum = next

`maximum`, `next`, `alpha`, `beta` and `sum` never depend on the channel. v2 computes them
once per CTA from the same header words: thread 0 replays the `max.f32` chain, the threads
evaluate `ex2.approx` from the same operands (`maximum - next`, `m - next`, same
`mul.rn` by LOG2E), and thread 0 replays the sum chain with the same `alpha = 0` rule. Each
channel thread then applies `acc*alpha + a*beta` in the same ascending order and the same
`div.rn` + BF16 RNE. Rustc emits separate `mul.rn`/`add.rn` (0 `fma` in both entries), so no
contraction differs. The only computed value that v1 discards is the first `alpha` (from
`-inf - next`); v2 computes and also discards it. Empty records are skipped by the same
`denominator != 0.0` test, and their accumulators are never read (the check poisons them
with NaN).

The design's "stop at the live split count" is subsumed: empty slots are dropped from the
entry list, so channel threads load only live accumulators. NInfer's weights-then-sum
(CHANGED form) was not implemented.

Check: `attention-reduce-v2-exact-check`. Old vs new, zero tolerance on every BF16 and FP32
word, over real `attention_split_fine_bf16_v2` workspaces (capacities 16, 65, 2048, 8192,
40,960 at the frozen 16-key slot rule, rows 1/2/5/8, pasts across tile and slot-cap
boundaries and 32,763) and synthetic workspaces (rows 1..8, slots 1..512 including 85, 256,
257, 511, 512, NaN-poisoned empty records, maxima spread 60). Third way: the FP64 attention
oracle gate (real) and a host FP64 merge (synthetic, relative 1e-4). Synthetic merge timing
for 1x85, 5x85, 8x512 slots is reported; it is not model throughput.

## H-1 SwiGLU side planes

`stream_forward/activation_planes.rs`. After the other plan hooks, when both prefill
SwiGLU schedules are `ninfer` and every bound MLP passes the same admission the enqueue uses
(shared NVFP4 input scale and factor, equal geometry, every row in 9..=max_rows), the
`mlp{8,4}.act.{silu,activated,raw}` buffers are planned at `min(max_rows, 8)` rows. Rows
1..=8 can still take the unfused `mlp_silu_product`; `layers::mlp` now fails rather than
launch it beyond the planned extent.

Host proof (aarch64 container): the side planes are written only at the SiLU-product step
and read by no later step (`side_planes_have_no_reader_in_the_forward_template`); every
fused route passes only `activation[0]`. At 2048 rows the planned extents drop by
355,123,200 B (2040 x 17408 x 10 B per section; the sections never overlap), the plan
validates, peak live bytes fall, and the arena total falls by at least 250 MiB (asserted).
Layout only: no kernel, launch or arithmetic change. No GPU check is needed or written.

## E-1 hardware NVFP4 quantize without the effective plane

Selector `MESH_SPECIALIZE_NVFP4_QUANTIZE_PACKED=off|on` (unset `on` since the A/B; was off).

- New entry `nvfp4_quantize_ninfer_packed`: `quantize_group_packed`, and a null `effective`
  skips the store. `nvfp4_quantize_ninfer` is unchanged.
- `prefill_fused_quant_packed` also accepts a null `effective`. Under the selector it runs at
  every NVFP4 fused row count, not only 65..=255, with a null plane.
- A4/TMA consumers (`nvfp4_swiglu_prefill`, `nvfp4_linear_add_prefill`) receive codes and
  scales only, through `nvfp4_quantize_codes`. The legacy `nvfp4_projection`
  (`nvfp4_linear` / A4 prefill), which takes an effective slot, still writes the plane.

Bit identity: the codes and scales come from `quantize_group_packed`. That is already
proven equal to the software encoder at every E2M1 tie and over a dense sweep on host
(`prefill_fused_quant_e2m1_tests`), and it was 108/108 bitwise on GPU in
[prefill-fused-quant-packed](prefill-fused-quant-packed-20261107.md). The only thing
dropped is a plane that no admitted consumer reads.

Check: `nvfp4-quantize-packed-exact-check`. It runs three ways at widths 5120 and 17408,
rows 1..2048 (14 classes) and global scales 0.5, 1 and 64:
- standalone: old vs new (plane written) vs new (null plane) vs host
  `nvfp4_quantize_reference`;
- fused: old `prefill_fused_quant` vs `prefill_fused_quant_packed` (null plane) vs the
  reference on the old normalized rows;
- a null plane must leave every guard byte untouched.

## E-2 fold the FP8-MLP residual add into the next norm

Selector `MESH_SPECIALIZE_PREFILL_RESIDUAL_FOLD=off|on` (unset off; rejected as default), in
`stream_forward/residual_fold.rs`.

In explicit prefill, the `residual_add_bf16(post.sum, mlp8.down.values -> hidden)` that
follows an FP8 down projection is deferred whenever the fused norm admits the shape. The
next input norm (`norm_projection_input`, GDN or attention) then launches
`prefill_fused_quant(input = post.sum, ids = null, branch = down, sum = hidden)` instead of
`(input = hidden, ids = identity, branch = null)`.

`residual_add_bf16` computes `add.rn.f32`, then `(bits + 0x7fff + lsb) >> 16`. The fused
kernel computes `fp32_add_rn`, then `encode_bf16_rne`: the same formula plus a NaN branch
that finite inputs never reach. It then normalizes the words it just rounded, which are
the same words the old path read back from `hidden`.

Every other reader flushes the deferred add as the same launch first:
- the NInfer GDN fused norm/gating;
- GDN recording;
- any non-admitted shape or misaligned pointer;
- the end of the body, so the final layer keeps its explicit add and the head sees a
  complete `hidden`.

The planner extends `post.sum` and `mlp8.down.values` back to the first input norm. A host
test proves both stay disjoint from the next layer's norm, code and scale buffers, `hidden`
and `row_ids` at 9..2048 rows.

Check: `residual-fold-exact-check`. Old explicit add plus identity-gather fused norm vs the
folded launch, zero tolerance on `hidden`, the normalized BF16, FP8 codes and row scales,
with and without the normalized plane, at rows 9..2048. Third way: host BF16 add for
`hidden` and the host FP8 quantize reference on the normalized rows.

Of the design's `layers.rs:627,648,673` sites, 627 and 673 (the FP8 MLP paths) fold. The
NVFP4 fallback at 648 keeps its explicit add: the design scopes E-2 to the FP8 MLP. Whether
that fallback is reachable in prefill was not traced.

## GPU A/B and default decisions (lead, candidate 45a260ea1e, `wave1-split-ab`)

Measured by the lead on Carrack, not by this worker. Generated tokens were identical in
every arm.

| Item | Selector arm | Result | Decision |
|---|---|---|---|
| G-1 | `MESH_SPECIALIZE_ATTENTION_REDUCE=v2` | decode +1.22% at 32K, peak +0 MiB | default `v2`; `v1` selectable |
| E-1 | `MESH_SPECIALIZE_NVFP4_QUANTIZE_PACKED=on` | prefill -0.86% at 8K, peak +0 MiB | default `on`; `off` selectable |
| E-2 | `MESH_SPECIALIZE_PREFILL_RESIDUAL_FOLD=on` | no gain (<= 0.04%), arena +20.0 MiB | rejected as default: +20 MiB, no gain; stays opt-in |

The default flips are host-side parse changes only (`candidate_checks/attention_split_reduce.rs`,
`stream_forward/nvfp4_quantize_schedule.rs`); the parse tests now pin `v2` and `on`. Wave-1
prefill moved by at most 0.75% overall (E-1 and E-2 about 0 at 32K).

## Not shipped / not bit-identical

None of the four items needed a non-identical change. Not done here: G-1's CHANGED form, and
E-3/E-4 (out of scope; E-4 is CHANGED).

## Unverified

- GPU operator checks (written, not run): ptxas registers/spill, sanitizers, timing.
- Whether `ex2.approx` evaluated in another thread is bitwise reproducible. It is a
  deterministic per-instruction function, but the check is the authority.
- H-1 plans assume both prefill SwiGLU schedules at their default `ninfer`. Any override
  keeps the full planes.
