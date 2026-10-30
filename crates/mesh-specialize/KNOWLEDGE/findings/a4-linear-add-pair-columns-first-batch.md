# A4 linear-add pair-column first batch

Status: private source and independent fixtures prepared, 2026-10-13. Not
registered, built, executed, qualified, or promoted. This implements one item-5
consumer-scheduling candidate against the DEFAULT
`nvfp4_a4_linear_add_prefill_tma128_ldm`, not an initial TMA/LDM port.

## Owned files

- `kernels/nvptx/nvfp4_a4_linear_add_pair_columns.rs`: original entry ABI and initialization.
- `kernels/nvptx/nvfp4_a4_linear_add_pair_columns/pipeline.rs`: private four-stage geometry and producer ownership copied from the baseline.
- `kernels/nvptx/nvfp4_a4_linear_add_pair_columns/consumer.rs`: literal pair schedule and unchanged retirement/epilogue barriers.
- `reference/nvfp4_a4_linear_add_pair_columns.rs`: logical G16 dot, explicit separate-rounding epilogue, and tile-snapshot in-place model.
- `reference/nvfp4_a4_linear_add_pair_columns/{codec,fixtures,tests}.rs`: independent codecs, native-scale traversal, and regression fixtures.
- This finding. No existing source, host routing, build manifest, shared helper, epilogue, PLAN, README, or assembly inventory changed.

## Frozen ABI and resources

Entry: `nvfp4_a4_linear_add_prefill_tma128_ldm_pair_columns`.
Exactly 14 parameters in original order:

```text
a const u8*, w const u8*, sa const u8*, sw const u8*,
residual const u16*, out mut u16*, m u32, n u32, k u32, factor f32,
map_a const u8*, map_sa const u8*, map_w const u8*, map_sw const u8*
```

The first four pointers remain unused legacy operands. SM120a, grid
`[n/128, ceil(m/128), 1]`, token tile fastest after the same linear raster,
block `[256,1,1]`, dynamic shared **83,008 bytes**, function limit raised.
No register cap, producer warp change, `setmaxnreg`, cache change, or dispatch change.
`n` is a positive multiple of 128, `k` a multiple of 256 at least 512,
factor positive finite. Invalid baseline extents return CTA-uniformly.

Four 16,384-byte code stages, four 4,096-byte scale slots, 64-byte barriers,
1,024-byte alignment slack. Slot retirement remains tied to the same empty waits.
The final 128x136 BF16 shared tile aliases code stages only after every MMA read.

Maps remain 64-byte-aligned global 128-byte CUtensorMaps, rank-2 u8,
element strides 1 and zero OOB fill:

| Map | Dimensions | Box | Swizzle |
| --- | --- | --- | --- |
| a | `[k/2,m]` | `[64,128]` | 64B |
| w | `[k/2,n]` | `[64,128]` | 64B |
| sa | `[k/16,m]` | `[16,128]` | none |
| sw | `[256,2*(n/128)*(k/64)]`, stride256 | `[256,8]` | none |

Residual/output cover `m*n` BF16 and are 16-byte aligned. Exact equality is allowed;
partial overlap is forbidden. All live residual tile reads finish before the CTA
barrier preceding global stores. Tail rows stage zero and never store past `m`.
The exact existing private `nvfp4_a4_linear_add/epilogue.rs` is included by path:
`MUL.RN(acc,factor)`, then `ADD.RN(decoded BF16 residual)`, then one BF16 RNE.
No FMA, earlier BF16 rounding, or reciprocal factor substitution.

## Scheduling hypothesis and invariants

Each K128 tile runs half0 then half1. Each half scopes pairs `(0,1)`, `(2,3)`,
`(4,5)`, `(6,7)` in that order. Each pair loads two weight fragments, applies
them to token row0 and row1, and ends the lexical scope before the next pair.
Each row activation also has its own scope. Literal accumulator indices remain.
Every accumulator visits the same tiles and halves and calls unchanged
`fragment::accumulate_loaded` with unchanged `Lanes` offsets and MMA operands.

Source-level per warp/K64 counts: eight weight x2 loads remain; activation x4
loads increase from two to eight; 16 MMAs remain. Weight scope shrinks from
eight fragments to two. Compiler hoisting/CSE and physical register allocation
are UNMEASURED. Repeated activation loads versus shorter weight live ranges is
an unmeasured hypothesis, not a gain or a register-count claim.

Full waits, warp convergence after waits, lane0 empty arrivals, thread0 empty
wait/refill, and warp convergence after refill remain in baseline order. Code and
scale geometry are unchanged. Both epilogue CTA barriers remain in place.

## Exact PTX inventory for parent integration

New inline/global PTX sites: **zero**. New code only calls existing sites below.
Macro-expanded counts describe source intent, not emitted PTX/SASS.

| Reused owner/site | Instruction or operation | Candidate use |
| --- | --- | --- |
| `nvfp4_a4_swiglu_tma/ptx.rs::coordinates` | five `mov.u32` special-register reads | original CTA raster |
| `ptx.rs` global shared declaration and `shared_base` | extern shared align1024, `mov.u32` address | original aligned window |
| `init_barrier` | `mbarrier.init.shared::cta.b64` | four full count1 and four empty count8 |
| `fence_barrier_init` | `fence.mbarrier_init.release.cluster` | initialization publication |
| `sync_all` | `bar.sync 0` | post-init CTA barrier |
| `wait_barrier` | `mbarrier.try_wait.parity.shared::cta.b64`, `selp.u32` | full and refill empty parity waits |
| `arrive` | `mbarrier.arrive.shared::cta.b64` | eight warp arrivals per consumed tile |
| `expect_tx` | `mbarrier.arrive.expect_tx.shared::cta.b64` | 16,384 odd / 20,480 even bytes |
| `load_tile` | `cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes` | a/w each tile, sa/sw even tiles |
| `sync_warp` | `bar.warp.sync 0xffffffff` | same prologue/wait/retire/refill convergence |
| `sync_consumers` | `bar.sync 1,256` | pre-stage and pre-store CTA barriers |
| `ldmatrix_x2`, via `Lanes::weight` | `ldmatrix.sync.aligned.m8n8.x2.shared.b16` | eight weight loads per half |
| `ldmatrix_x4`, via `Lanes::activation` | `ldmatrix.sync.aligned.m8n8.x4.shared.b16` | eight activation loads per half |
| `word`, via `Lanes` | `ld.shared.b32` | unchanged activation/weight scale loads |
| `nvfp4_linear::mma_nvfp4`, via `accumulate_loaded` | `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3` | 16 MMAs per half, same per-accumulator K order |
| `nvfp4_a4_linear_add/epilogue.rs::multiply_rn`, `add_rn` | `mul.rn.f32`, `add.rn.f32` | separate arithmetic unchanged |
| epilogue `put` | `st.shared.b32` | unique staged BF16 pairs |
| epilogue `finish` | `ld.shared.v4.b32`, `st.global.v4.b32` | live-row 16-byte output vectors |

BF16 decode, residual u32 pointer reads, integer RNE, and address arithmetic are
Rust operations reused from the epilogue, not new inline PTX sites.
Register count, SASS, occupancy, spills, JIT acceptance, and throughput: NOT RUN.

## Independent fixtures and checks

Fixtures were written before the candidate. No device imports, lane mapping,
shared-memory swizzle helper, or existing reference codec is used. Native scale
packing traverses block/quartet/row-low/row-high/group-low, separately from the
offset accessor; literal expected offsets cross row31/32/63/64/127/128/255 and
group3/4/7/31/1087. Signed E2M1 and signed/nonuniform E4M3 G16 products cover
both K512 and K17408, including the final G16 group and both N128 blocks.
Signed scale fixtures exercise the logical oracle; the parent's hardware fixture
admission must separately respect the baseline MMA's `ue4m3` scale contract.

The cancellation witness uses acc bits `0x3f800001`, factor `0x3f7ffffe`,
residual BF16 `0xbf80`: separate operations produce +0; FMA produces BF16
`0xa880`. Other fixtures test factor direction, signed BF16 tie-to-even,
full dot-to-epilogue output, exact in-place snapshots, and untouched tail canaries.
M cases: 127/128/129/255/256/257/511/512/513. Reject malformed packed/scale/residual
extents, invalid shape/K, overflowed output extent, out-of-range coordinates,
nonfinite scales, and invalid factors.

`logical` is a sequential FP64 mathematical oracle. `output_at` rounds that dot
to FP32 before the separately rounded epilogue. Neither models tensor-core internal
reduction. Independent oracle comparisons cannot replace exact baseline/candidate
bit comparisons. `finish_in_place` models alias semantics, not device synchronization.

Owned Rust files formatted using `rustfmt --edition 2024 --config skip_children=true`
with every owned path explicitly listed. This avoids formatting the reused epilogue.
All seven Rust files are below 250 nonblank/noncomment lines, all functions below
200 physical lines. LSP reports unlinked-file hints: registration intentionally
has not happened, so these are not compiler/type-check evidence. No Cargo, build,
GPU, SSH, installation, Git mutation, or nested workers were run. Tests are prepared,
NOT RUN; no red/green execution receipt is claimed.

## Parent registration and qualification requirements

1. Add private module registration in `kernels/nvptx/probes.rs`; add the independent
   reference module by path in `src/lib.rs`. No Cargo dependency is needed. Run the
   nine prepared reference tests under the parent's serial Cargo slot. Mutation-check
   FMA, reciprocal factor, row-major native-scale indexing, and tail-store mistakes.
2. Record the reused sites above in the parent-owned assembly inventory and include
   this new source in the parent-owned PTX provenance/input inventory. Preserve the
   current 128/256 routing and existing on/off controls; any new selector stays private
   and default-preserving until separately authorized.
3. Build SM120a PTX, retain hashes/toolchain/revision/overlay, and inspect exact-entry
   registers/spills/SASS before timing. Check whether the compiler preserves pair
   lifetimes or hoists loads. Set the 83,008-byte dynamic shared function limit.
4. Compare every candidate output bit to DEFAULT tma128_ldm over signed codes,
   legal nonuniform scales, cancellation, both K widths, all listed tails,
   disjoint and exact residual==out, and poisoned output/canaries. Compare independent
   logical products separately. Never weaken checks to admit the candidate.
5. Run unfiltered memcheck/synccheck/racecheck and current-model quality/state gates.
   Only then run matched operator and seven alternating full-request pairs against
   unchanged default and pinned NInfer. No gain or qualification is claimed here.

Historical continuation item5 and `prefill-gemm-regs-20261011.md` remain intact.
The old 384-thread WS spills/-19%, failed 288-thread launch, and stage regressions
are not relabeled as this candidate. Their receipts and option-off control remain.
Source baseline is the current worktree file read during this task; no new revision
hash was asserted. Parent must bind final evidence to its immutable revision plus
owned overlay. Device/driver/clocks/compiler for this candidate are not measured.

Source removed in this change (refactor(mesh-specialize): drop unregistered device candidate sources); see git history.
