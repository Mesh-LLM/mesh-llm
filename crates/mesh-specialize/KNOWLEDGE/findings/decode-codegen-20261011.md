# Decode codegen candidates, 2026-10-11

Status: Negative. MESH_SPECIALIZE_DECODE_CODEGEN=v2 is token-identical but slower: decode 60.91/61.07 tok/s vs v1 63.86/63.83 (pg19-512/story-128). Default stays v1.

Evidence: KNOWLEDGE/evidence/wave-defaults-20261011/ (Carrack RTX 5090, OUT=256 decode/MTP4, 2 reps prefill/chunked, commit 5bb1bad95).

Target: the three decode kernels whose per-launch gap to NInfer d44ab584 is codegen,
not schedule ([gap summary](ninfer-gap-summary-20261010.md)):

| Kernel (v1 entry) | Ours | NInfer | Launches/token |
| --- | --- | --- | --- |
| NVFP4 SwiGLU A16 (`nvfp4_swiglu_a16_act`) | 80 us | 65 us | 56 |
| FP8 GDN input + conv (`fp8_a16_gdn_conv_decode`) | 65 us | 53 us | 48 |
| FP8 linear+add A16 (`fp8_a16_linear_add_decode`) | 27.8 us | 22.5 us | 72 |

Same schedule, same arithmetic, same chain and reduction order as NInfer. The gap is
therefore in the emitted SASS. NInfer source is not available locally, so the
hypotheses below come from our source and PTX patterns and must be confirmed against
NInfer's SASS with `evidence/decode-sass-20261011/sass.sh`.

## Already tried (do not repeat)

- Static-K unroll for SwiGLU: kept (K = 5120, ten phases).
- Plain code loads instead of `ld.global.nc` for weights: no change.
- Software prefetch of the next phase: slower.
- Full static-K unroll for FP8 decode: slower (58.6 vs 63.0 tok/s).

v2 does not unroll FP8 K statically and does not prefetch across phases. It batches
loads within a fixed group of phases and leaves the loop structure alone.

## Diagnosis hypotheses

H1. Loads are not issued ahead of the FMAs. The v1 load helpers are `options(pure,
readonly)`. LLVM may therefore sink each load next to its first use. In the FP8
mainloop the two-phase body then interleaves load, wait, convert and FMA instead of
four `LDG` in flight (two phases x two rows plus activations). Per-warp memory-level
parallelism is the limit for a streaming GEMV at roughly 65% of bandwidth.
Check: `ldg_before_first_ffma` in `summary.tsv`.

H2. Weight codes occupy L1. Codes are read exactly once per launch. NInfer uses
`__ldg` on `uint2`; the SASS may carry `.EF`/`.LU`/no-allocate hints that ours lacks
(`LDG.E.64.CONSTANT` only). The activation is re-read by every warp, so it wants
caching, but v1 reads it with a plain `ld.global.v4` (`LDG.E.128`) and not through the
read-only path.

H3. Epilogue serialization in GDN conv and linear+add. After the shuffle reduction,
lane 0 issues dependent global loads one after another: row scale; for GDN QKV also 3
history and 4 tap loads, each waited before the FMA chain. Per row that is 8 loads in
series with ~500-800 ns of DRAM latency each when cold; two rows per warp double it
unless the compiler overlaps them. NInfer reads its epilogue operands before or while
the reduction runs. The GDN kernel has the largest gap (65 vs 53 us), and this is the
one place where it has more epilogue work than the other two.

H4. Address arithmetic. `weight.add(row.min(last) * k + lane_value)` and
`phase * 256` offsets produce 64-bit `IMAD.WIDE`/`IADD3.X` chains in the loop. Moving to
per-batch pointer increments leaves immediate offsets in the loads (`[R+0x100]`).
Check: `imad_wide`, `addr_int_*`.

H5. Two serial reductions. Each warp owns two rows and runs two sets of five
dependent shuffle+add levels back to back (10 x ~30 cycles). Interleaving the two
independent reductions halves that latency. SwiGLU has the same shape (gate and up).

H6. Predicated tail. FP8 `k % 256 == 0` has no tail, but the dynamic-`K` loop keeps a
runtime trip count with a remainder block. SwiGLU's static path has none. Not changed
here because a static FP8 unroll was already measured slower; v2 only changes batch
size (4/2/1 phases) at runtime.

## v2 variants

Selector: `MESH_SPECIALIZE_DECODE_CODEGEN` = `v1` (default) or `v2`
(`src/kernels/decode_codegen.rs`). `v2` makes
`stream_forward/functions.rs` resolve the `_v2` symbol for each of the three kernels;
launch arguments, grid and block are unchanged, so no other host file changes. The
`*_report()` JSON still prints the v1 name (host selection counts are unchanged);
confirm the variant from the PTX entry list or the `MESH_SPECIALIZE_DECODE_CODEGEN`
value in the run environment.

| Entry | Changes | Addresses |
| --- | --- | --- |
| `fp8_a16_linear_add_decode_v2` | `mainloop_v2`; scale and residual loaded by lane 0 before the mainloop; `warp_reduce_pair` | H1 H2 H3 H4 H5 |
| `fp8_a16_gdn_conv_decode_v2` | `mainloop_v2`; scale, three history and four tap values loaded by lane 0 before the mainloop (QKV rows only); `warp_reduce_pair` | H1 H2 H3 H4 H5 |
| `nvfp4_swiglu_a16_act_v2` | non-`pure` ordered loads, two phases (all scale, code and activation loads of both) before their conversions and FMAs; `no_allocate` codes; `.nc` activations; `warp_reduce_pair` for gate and up | H1 H2 H5 |

`mainloop_v2` (`fp8_a16_decode.rs`): code loads use
`ld.global.nc.L1::no_allocate.v2.u32` and the activation `ld.global.nc.v4.u32`; both
are not `pure`, so source order is kept and four phases' loads (16 `LDG`) issue before
the first FMA; pointers advance by `4 * 256` per batch, so the loads carry constant
offsets. Remainder phases run in batches of 2 and 1. The v1 loop is `pure` loads in a
two-phase body.

### Arithmetic equivalence

Per output the FMAs, their chain assignment (`pair p -> chains (2p)&3, (2p+1)&3`),
phase order, `add_rn` chain sum 0..3 and the five shuffle levels with `add_rn` are
the v1 operations in the v1 order. `warp_reduce_pair` issues two independent reductions
level by level; each value still sees `x += shfl_down(x, 16, 8, 4, 2, 1)`. The
epilogue values (scale, residual, taps, history) are read before the mainloop instead
of after it; no thread writes them in between (history and residual are owned by the
same lane 0, and output is written only in the epilogue). Expected: bit-identical BF16
outputs and tokens. Loads that touch memory the launch also writes (residual, which
may alias `out`, and history) use the coherent `ld.global`; all others use `.nc`.

Contract added for v2: `input` and `weight_scale`/`conv_weight` are not written during
the launch, which already holds for the stream graph.

### Known risks

- Eager epilogue loads raise live registers across the mainloop (about 2 + 2 + 8 per
  warp in GDN QKV). Only lane 0 uses them, but the registers are allocated for all
  lanes. If ptxas reports a lower occupancy than v1 (256 threads/CTA), drop to loading
  the history only. Check `ptxas_regs` in `diff.txt`.
- Four-phase batching needs 16 outstanding 8-byte loads per lane in flight; with
  K = 5120 (20 FP8 phases) this is five full batches and no remainder. Smaller K (the
  4096-wide projections) use batches of 4.
- `L1::no_allocate` is a hint. ptxas may emit it as `LDG.E.64.CONSTANT.EF` or drop it.
- SwiGLU v2 with the two-phase batch may spill: 2 x (2 scales + 4 code words + 8
  activation words) = 28 registers live at the batch boundary plus 8 chains.

## Parent test plan

1. Build PTX, then `bash crates/mesh-specialize/KNOWLEDGE/evidence/decode-sass-20261011/sass.sh`
   on Carrack (PTX via `/tmp/ptx.sh`, NInfer SASS from
   `/home/ndizazzo/dev/oss/ninfer/build`). Read `diff.txt` first. Confirm which of
   H1 to H6 the NInfer SASS shows (`ldg_before_first_ffma`, `ldg_ef`/`ldg_lu`,
   `imad_wide`, `bra`) before measuring, and drop variants whose hypothesis is not
   there. v1 vs v2 register and spill counts are in the same file.
2. Token equality, plain decode, BF16 KV, `MESH_SPECIALIZE_DECODE_CODEGEN=v2`:
   story-128 must hash `e3266aa9`, pg19-512 must hash `44ce928a`. Also run once with
   `v1` as the control. Any mismatch is a bug in v2, not a tolerance question.
3. Op timing, cold cache, per launch against the table above: `STREAM_PROFILE=decode`
   with `DECODE_GRAPH=off` (see [decode profile](stream-decode-profile-20261008.md)) at v1 and v2;
   record SwiGLU, GDN conv and linear+add us per launch. Then graph-on tokens/s,
   at least five trials per workload, same GPU0 and clocks.
4. If one kernel wins and another loses, the selector is per process, so split it
   by kernel before promoting (a follow-up; not built).
5. Sanitizers (memcheck, synccheck, racecheck) on one v2 decode token; the
   lane-0 predicated loads must not report out-of-bounds on clamped tail rows.
6. Promote only after (2) and (3). Update this entry, `KNOWLEDGE/README.md` and
   `asm-inventory.md` with the measured result, or record the miss in `dead-ends/`.

## Files

- `kernels/nvptx/fp8_a16_decode.rs` (`mainloop_v2`, `load_codes_stream`,
  `load_activation_pairs_nc`, `lane0_load_nc_u16`, `lane0_load_u16`, `warp_reduce_pair`)
- `kernels/nvptx/fp8_a16_linear_add.rs::fp8_a16_linear_add_decode_v2`
- `kernels/nvptx/fp8_a16_gdn_conv.rs::fp8_a16_gdn_conv_decode_v2`
- `kernels/nvptx/nvfp4_swiglu_a16.rs::nvfp4_swiglu_a16_act_v2`
- `src/kernels/decode_codegen.rs` (selector and unit tests),
  `src/kernels.rs`, `src/kernels/cuda/stream_forward/functions.rs` (three `get()` sites)
- `KNOWLEDGE/evidence/decode-sass-20261011/sass.sh`
