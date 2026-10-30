# A4 SwiGLU pair-column source candidate, 2026-10-13

Status: private source/reference prepared, unregistered and unqualified. This is
item 5 of `optimization-continuation-20261013.md`, not completion of that item.
Baseline is the current default `nvfp4_a4_swiglu_prefill_tma_ldm`, not legacy
`ld.shared` consumption, `_ldm_split`, or warp specialization. Historical WS
168-register spills and 19% regression, plus negative stage trials, remain valid
negative evidence. No original source, findings, inventory, or dispatch changed.

## Owned files

All paths below are relative to `crates/mesh-specialize/`.

- `kernels/nvptx/nvfp4_a4_swiglu_pair_columns.rs`: entry and launch contract.
- `kernels/nvptx/nvfp4_a4_swiglu_pair_columns/pipeline.rs`: private copied layout/issue plumbing.
- `kernels/nvptx/nvfp4_a4_swiglu_pair_columns/consumer.rs`: pair schedule and barrier loop.
- `reference/nvfp4_a4_swiglu_pair_columns.rs`: checked logical reference and result planes.
- `reference/nvfp4_a4_swiglu_pair_columns/arithmetic.rs`: independent codecs/dot/epilogue.
- `reference/nvfp4_a4_swiglu_pair_columns/scales.rs`: native/logical scale conversion.
- `reference/nvfp4_a4_swiglu_pair_columns/fixtures.rs`: hand-sum packed fixtures.
- `reference/nvfp4_a4_swiglu_pair_columns/tests.rs`: prepared CPU checks.
- `KNOWLEDGE/findings/a4-swiglu-pair-columns-first-batch.md`: this record.

## Exact ABI and resources

Entry `nvfp4_a4_swiglu_prefill_tma_ldm_pair_columns` has the original 17 arguments
in this order and these types:

```text
_a, _sa, _gate_w, _gate_sw, _up_w, _up_sw: *const u8
out: *mut u16
m, n, k: u32
global_factor: f32
map_a, map_sa, map_gate, map_gate_sw, map_up, map_up_sw: *const u8
```

The first six pointers remain unused legacy ABI fields. Target SM120a, grid
`[n/64, ceil(m/256), 1]`, block `[256,1,1]`, dynamic shared 91,200 bytes with the
function limit raised. Linear CTA index `block_y*grid_x+block_x` is re-rastered
with token tile fastest. Three 24,576-byte code stages, two 8,192-byte scale
slots, 64 barrier bytes, and 1,024 alignment slack are unchanged. The 36,864-byte
epilogue tile aliases retired code stages. No register cap or producer warp change.
K is a multiple of 256 and >=384, so smallest admitted K is 512. N is a multiple
of 64, M positive, factor positive finite. The original uniform invalid-shape
return remains. No new factor runtime guard changes the caller contract.

Maps remain 64-byte-aligned encoded 128-byte CUtensorMaps, u8/rank2,
element strides 1, no interleave, zero OOB fill, and no L2 promotion. Allocation
bases align to 16 bytes. Dims/stride/box/swizzle are unchanged:

| Map | Dims | Byte row stride | Box | Swizzle |
| --- | --- | --- | --- | --- |
| A | `[k/2,m]` | k/2 | `[64,256]` | 64B |
| gate/up codes | `[k/2,n]` | k/2 | `[64,64]` | 64B |
| SA | `[k/16,m]` | k/16 | `[16,256]` | none |
| gate/up SW | `[256,2*ceil(n/128)*(k/64)]` | 256 | `[256,8]` | none |

SW remains native M128x4 with N padded to 128 rows. Output is 16-byte aligned
and covers M*N BF16. All buffers and maps stay live and disjoint until completion.
Coordinate/extent arithmetic must satisfy the original bounded i32/u32 contract.
Token tails read zero-filled TMA rows and do not write outside M.

## Schedule and invariant argument

Each K128 tile runs half 0 then half 1. Within a K64 half, literal c=0,1,2,3
each loads gate fragment c and up fragment c+4, reuses both across activation
fragment rows 0,1,2,3, then leaves that lexical scope before loading the next pair.
Weight offsets are gate `[8*c,128*c]`, up `[64+8*c,2048+128*c]`, exactly the
default `lane_weight!` offsets. Unchanged `Lanes::new`, `activation`, `weight`,
and `accumulate_loaded` supply the original words, scales, and MMA instruction.
Every accumulator sees one update per half in the same tile/half order.

Source-level retained weight operands are two three-word fragments rather than
eight. This is a liveness hypothesis, not a measured register allocation or gain.
Per warp/half, weights remain eight x2 loads and MMA remains 32 instructions;
activations become sixteen x4 loads rather than four. Compiler scheduling could
change physical lifetimes. No SASS, register, spill, occupancy, or speed claim.

Thread 0 initializes full barriers with count 1 and empty barriers with count 8,
publishes initialization, then all 256 threads join bar.sync 0. Thread 0 fills
three initial stages. Each tile waits full parity `(tile/3)&1`, reconverges the
warp, consumes both halves, syncs the warp, and lane 0 arrives empty. Thread 0
waits the same empty parity before issuing tile+3, then reconverges warp 0.
Code stage is tile%3; scale slot is `(tile/2)%2`, loaded only on even tiles.
Each warp retires tiles in order, so stage release also retires both older
readers of a reused scale slot. Final bar.sync 1,256 retires all MMA reads;
another publishes epilogue staging before the unchanged guarded vector stores.

## PTX sites and independent reference

No new inline PTX or dynamic shared symbol was added. These reused sites must
be associated with this entry by the parent in the common asm inventory:

| Owner/site | Instructions | Reference/check obligation |
| --- | --- | --- |
| TMA ptx `coordinates`, `shared_base` | mov.u32 special registers/shared symbol | frozen grid/raster/shared contract |
| `init_barrier`, `fence_barrier_init` | mbarrier.init.shared::cta.b64; fence.mbarrier_init.release.cluster | original initialization counts and CTA publication |
| `sync_all`, `sync_consumers`, `sync_warp` | bar.sync 0; bar.sync 1,256; bar.warp.sync | converged loads, retirement/staging; parent synccheck/racecheck |
| `wait_barrier` | mbarrier.try_wait.parity; selp.u32 | unchanged full/empty parity protocol |
| `arrive`, `expect_tx` | mbarrier.arrive; mbarrier.arrive.expect_tx | eight warp arrivals, 24576 code bytes plus 8192 on even tiles |
| `load_tile` | cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes | unchanged six map boxes and disjoint destinations |
| `Lanes::activation/weight` via TMA ptx | ldmatrix.sync.aligned.m8n8.x4/x2.shared.b16; ld.shared.b32 scales | independent decoded group16 products/native offset fixtures; GPU operand equality pending |
| `accumulate_loaded` via nvfp4_linear | mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 | logical E2M1/E4M3 products; hardware reduction comparison pending |
| included SwiGLU epilogue | mul.rn.f32; ex2.approx.f32; add.rn.f32; div.rn.f32 | both branch factor RN, FP32 SiLU, single integer BF16 RNE |
| included epilogue staging/finish | st.shared.b32; ld.shared.v4.b32; st.global.v4.b32 | per-output fixtures, tails and parent poison/sanitizer checks |

The reference decodes logical group16 products into f64 sum/absolute-sum planes,
rounds each mathematical dot to FP32, applies FP32 factor independently to both
branches, evaluates FP32 SiLU with CPU exp2, then rounds the FP32 product once
to BF16 RNE. It does not copy fragments or emulate tensor-core internal reduction.
CPU exp2 is NOT hardware ex2.approx bit-identity proof. Float narrowing of the
logical sum deliberately models the FP32 boundary, not a lossless integer cast.

Reference tests and hand fixtures were written before the candidate source.
Prepared tests cover all signed E2M1 codes including negative zero, E4M3 zero,
subnormal/unit/nonuniform/max-finite scales, five-term cancellation with raw
gate/up sums 3/6 and absolute sums 9/18, both-factor FP32 RN near a tie, FP32
SiLU product about 3.679085 and BF16 0x406b, BF16 even/odd/negative ties and NaN,
M=255/256/257/511/512/513 at K512, K5120 with a term at K5104, and wrong shapes,
factor values, and all six buffer extents. Row/channel distinguishing fixtures
cross M256, N64/N128, signed gate channels, and nonuniform weight scale groups.
Independent native offset fixtures at K512 are `(row,group)->byte`:
`(0,0)->0`, `(31,3)->499`, `(32,0)->4`, `(63,4)->1012`, `(64,7)->523`,
`(127,7)->1023`, `(128,0)->4096`, `(129,5)->4625`. Conversion checks use literal
native positions rather than expecting one conversion's formula from the other.

## Verification and parent continuation

Ran owned-file-only `rustfmt --edition 2024 --config skip_children=true` and its
`--check` form. `skip_children=true` prevents traversing the unchanged included
epilogue. All owned Rust files have at most 172 total lines, hence below 250
pure LOC; all functions are below 200 total lines. LSP diagnostics requested on
each Rust file return only `unlinked-file`, not compile/type validation. No Cargo,
build, CPU test execution, Miri, SSH, GPU, sanitizer, Git mutation, or install ran.
Device PTX is not Miri-executable; actual safety qualification remains parent-owned.
Revision/binary/PTX hashes, GPU/driver/clocks/toolchain: not measured in this batch.

Parent integration required, not performed:

1. Add private device module in `kernels/nvptx/probes.rs`; keep original TMA module
   registered because this candidate imports its public(crate) fragment/PTX helpers.
2. Add path registration in `src/lib.rs` for the reference and run the prepared
   tests under the parent's serial Cargo slot. Register source/build dependencies
   wherever the existing PTX build contract requires them.
3. Add this entry's reused-site record to `KNOWLEDGE/asm-inventory.md`, and update
   parent-owned PLAN/knowledge index only when appropriate.
4. Add isolated opt-in launch selection with the exact ABI/resources above;
   leave default `_ldm` and all existing knobs unchanged. Compare actual GPU
   output against default `_ldm`, the independent logical oracle with justified
   arithmetic bounds, poisoned output/tails, and unfiltered sanitizers.
5. Retain entry-specific PTX/SASS/register/spill evidence before any performance
   experiment. Only qualifying paired operator/full-request evidence can decide
   whether the extra activation loads are worthwhile. Preserve negative results.

Stop condition met: private source, reference, prepared fixtures, and this handoff
exist. Registration, compilation, executable tests, GPU identity/safety/quality,
and performance qualification are explicitly NOT RUN. No default promotion.

Source removed in this change (refactor(mesh-specialize): drop unregistered device candidate sources); see git history.
