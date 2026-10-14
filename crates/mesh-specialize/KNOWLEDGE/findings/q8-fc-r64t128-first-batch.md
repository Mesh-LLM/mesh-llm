# Private Q8 FC R64T128 first batch

Status on 2026-10-13: candidate, independent CPU oracle, and eight CPU tests
prepared. The 2026-10-14 GPU qualification and decision are recorded below;
the original first-batch limitations remain historical.

## Files and parent integration

- `kernels/nvptx/native_mtp_q8_fc_r64t128.rs` owns the entry and tile arithmetic.
- Its `staging.rs` owns cooperative direct-parent loading and inactive-token zeroing.
- Its `instructions.rs` owns private PTX, without editing or importing frozen helpers.
- `reference/native_mtp_q8_fc_r64t128.rs` owns full-parent boundary checking.
- Its `arithmetic.rs` owns scalar G32 and independent mathematical FP64 arithmetic.
- Its `tests.rs` owns signed, cancellation, RNE, boundary, and token-tail fixtures.

Parent must add the private module to its PTX compilation root and the reference
to its validation module before building or running tests. No registry changes
have been made. Preserve existing T1/T5 entries. Proposed selector remains
parent-owned `MESH_SPECIALIZE_MTP_Q8_FC_PREFILL=window|r64t128`, default `window`.
Do not silently replace the current `execution/wide.rs::project_fc` window path.

## Exact ABI and resource contract

```rust
pub unsafe extern "ptx-kernel" fn native_mtp_q8_fc_r64t128(
    codes: *const u8,
    scales: *const u16,
    input: *const u16,
    output: *mut u16,
    tokens: u32,
)
```

Fixed row-major codes `[5120,10240]`, signed i8 two's-complement bits, unchanged
52,428,800-byte parent. Scales `[5120,320]` IEEE FP16, unchanged 3,276,800-byte
plane. Code -128 and finite negative or zero scales are valid arithmetic inputs.
Input `[tokens,10240]` BF16, output `[tokens,5120]` BF16, both token-major.
No transpose/repack, parent slicing, padding requirement, or temporary allocation.
Buffers are disjoint and remain live until stream completion. Byte codes need
byte alignment; word planes need two-byte alignment. Require finite input/scales
and finite FP32 intermediate/results, enforced by host qualification/admission.

Launch on sm80+ with block `[256,1,1]`, grid `[80,ceil(tokens/128),1]`,
`tokens=1..=2048`. Parent initially routes only wide prefill, never frozen T1/T5.
Exact static shared allocation is 10,496 bytes per CTA, aligned 16, dynamic shared
zero. Offsets: codes 0..2048, BF16 inputs 2048..10240, decoded FP32 scales
10240..10496. Each thread retains eight four-FP32 accumulator fragments, 32 live
FP32 output values, plus temporary MMA operands. Actual register count/spills
must be read from compiled PTX/SASS; no launch-bounds or occupancy claim is made.

## New reduction schedule

Grid x owns 64 output rows; grid y owns 128 tokens. Eight warps form a 4-by-2
row/token arrangement. Warp `w` owns rows `16*(w/2)..+16` and tokens
`64*(w%2)..+64`. Eight m16n8 fragments per warp cover those 64 tokens.
No warp-to-warp K reduction, split-K scratch, atomic output, or tensor-core
scale dequantization occurs.

For groups g=0..319 in ascending order, stage 64-by-32 raw codes and 128-by-32
BF16 inputs. Convert signed codes exactly to BF16 registers. Reset each G32 dot
to FP32 zero; execute m16n8k16 BF16 MMA for k=32*g..+16, then +16..+32, with
FP32 accumulation. Decode each row's FP16 scale to FP32; one `fma.rn.f32`
per output accumulates `dot*scale+previous`. After group 319, convert output
with `cvt.rn.bf16.f32`. This differs from the current eight-split sliced-K order.
It neither materializes BF16 scaled weights nor assumes scaled Q8 is BF16-exact.

For lane l and fragment f, the A code pairs use rows `l/4`, `l/4+8` and
K pairs `2*(l%4)` and `2*(l%4)+8` within each K16 half. B pairs use token
`l/4` within the fragment and those K pairs. Output fragment index i maps to
row `l/4+8*(i/2)` and token `2*(l%4)+(i%2)` within its 16-by-8 tile.
These are explicit register fragments, not ldmatrix or a swizzled parent.

Each group has two unconditional CTA barriers: after staging and after all
consumers finish. All 256 threads execute all 640 barriers and every MMA even
on the final token tail. Every staged input word is initialized each group;
`token < tokens` guards pointer formation and load, otherwise stores BF16 zero.
Output pointers are formed only for live tokens. No stale/poison shared value
is consumed. These are source invariants, not sanitizer receipts.

## Independent oracle and prepared tests

`Parent::new(codes, scales)` requires the complete fixed-shape parent planes and
finite signed FP16 scales. `run(&parent, input_bf16, selected_rows)` returns
token-major selected-row `scalar_f32`, `output_bf16`, `mathematical_f64`, and
`mathematical_error_bound`. Selected unique rows permit bounded CPU trials without
shrinking K, G32, or parent geometry. Supply 0..5120 for full output checking.
The reference imports no device code, packing, tile coordinates, or FC reference.

Scalar FP32 uses 32 ascending FMAs per group, then a scale FMA across 320 groups.
Tensor-core internal addition order is not claimed to match scalar order. The
separate FP64 logical dot accumulates exact dyadic terms and reports a conservative
FP64 summation bound based on absolute term sum. That bound is not a GPU FP32
tolerance. Parent must establish comparison budgets before observing candidate
errors; never let this candidate set its own admission threshold.

Eight prepared tests cover -128 with negative and unequal group scales, cancellation
within and between groups, positive/negative BF16 RNE ties, signed FP16 zero and
subnormals, complete-parent indexing at rows 0/63/64/5119 and K10239 with
T127/T128/T129, malformed extents/row maps/NaN input, and nonfinite scale rejection.
Tests are unrun. CPU tail tests establish only oracle indexing, not GPU load safety.

## Parent qualification plan

1. Link private modules, format only owned files, compile host tests and the PTX
   under the pinned toolchain. Run the eight CPU tests and existing FC tests.
   Record module/source/PTX hashes, entry ABI, shared bytes, registers, spills.
2. Run full N5120/K10240 operator cases at T127/128/129, then 255/256/257,
   2047/2048 and the broader ledger row matrix where admitted. Include distinct
   token/row/K sentinels, -128, finite negative scales, zero scales with nonzero
   codes, subnormal scales, RNE ties, and cancellation. Compare selected rows
   against independent FP64 and scalar diagnostics using predeclared budgets.
3. For T127/128/129, allocate exactly the active input/output bytes with guards.
   Also run padded inputs with every inactive token filled first with `0x7fc1`
   BF16 NaNs, then `0x7f80` infinities, while passing the original active token
   count. Active outputs must match across poisons. Poison all output/guard words
   with two distinct patterns; require every live output overwritten and every
   inactive/guard word unchanged. Repeat using nonzero token-window offsets.
4. Run memcheck, synccheck, racecheck on both poison cases and exact-sized tails;
   retain unfiltered summaries. Exercise graph/eager launches and repeated slot
   reuse. Miri cannot execute NVPTX inline assembly; it is not device evidence.
5. Qualify actual frozen-layout FC weights and arbitrary native stem activations,
   then full draft acceptance, greedy equivalence, state/cursors, rejection/EOS,
   and long quality independently of the dirty teacher slot-zero experiment.
6. Only after safety/arithmetic gates, compare fresh `window` versus `r64t128`
   processes using alternating seven pairs, same model/capacity/chunks/cache.
   Report FC events, combined draft+teacher, and full-request timings separately.
   Unqualified SIMT staging overhead, 640 barriers, and register pressure can lose
   despite wider weight reuse. Do not promote on operator timing alone.

## PTX sites for parent inventory

All sites are in private `instructions.rs`. Parent owns `asm-inventory.md` edits.

| Function | Instructions / purpose | Reference or pending qualification |
| --- | --- | --- |
| `widen` | `cvt.u64.u32` exact index widening | Host fixed extent contract |
| `coordinates` | `mov.u32` tid.x/ctaid.x/ctaid.y | Full-output and tail sentinel trials |
| `base` | `.shared .align 16 .b8`, `mov.u64` | Exact 10496-byte resource inspection |
| `barrier` | `bar.sync 0` | Uniform group loop, pending synccheck/racecheck |
| `store_byte` | `st.shared.u8` | Unique staging loaders, pending racecheck |
| `store_half` | `st.shared.u16` | Live-or-zero input staging, poison trials |
| `store_f32` | `st.shared.f32` | Per-row decoded scale staging |
| `load_word` | `ld.shared.u32` | Explicit B fragment map, independent oracle |
| `load_f32` | `ld.shared.f32` | Row-scale fixture |
| `signed_pair` | `ld.shared.u16`, `shl.b32`, `shr.s32`, `cvt.rn.f32.s32`, `cvt.rn.bf16.f32`, `mov.b32` | Signed-extreme fixture |
| `mma` | `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` | Independent G32 scalar/FP64 diagnostics, pending GPU |
| `half` | `cvt.f32.f16` | Signed/subnormal scale tests |
| `fma` | `fma.rn.f32` | Cancellation and independent group reference |
| `bf16` | `cvt.rn.bf16.f32` | Positive/negative RNE tie fixture |

LSP checks were requested on all six new Rust files. The independent reference
and private instructions module report `unlinked-file`, so LSP cannot certify
their types. Other checks returned no diagnostics, which is not compilation.
Build/test/GPU qualification remains exclusively parent-owned and NOT RUN.

Durable rule: unchanged packed weights and wider token reuse do not imply
unchanged arithmetic. Admit this schedule only with independent arithmetic,
inactive-load safety, acceptance, quality, and matched full-request evidence.

## Qualification 2026-10-14

Qualified with the C128-pair K/V candidate in [the retained receipts](../evidence/q8-prefill-20261014/).
The FC selector is `MESH_SPECIALIZE_MTP_Q8_FC_PREFILL=window|r64t128`, default
`window`; the paired selector is recorded in the evidence README. Built xtask
`acab92e5…` and PTX `f1b02ffb…` came from staged tree `18d16bf4`.

Run 2026-10-14 10:18–13:02 EDT covered OFF, FC-only, KV-only, and ON. Identity
was 24/24 identical versus OFF across MTP1/MTP4, BF16/FP8, and inputs 512/2048,
at 256 tokens per case. For ON-arm MTP4 BF16, synccheck graph/eager had 0 errors;
racecheck graph/eager had 0 hazards filtered to `regex=native_mtp` only. This
does not prove full-model race freedom. There was no OOM; racecheck peaked near
16.5 GB.

Timing had 7 AB/BA pairs and 84 valid samples (`ninfer=OFF`, ours=ON,
`gate FAIL`, complete=true). Decode ON/OFF was MTP1 0.9998/0.9990/0.9962 and
MTP4 0.9994/0.9982/0.9943 at 512/2048/8192. Decode failed at 2048 and 8192
for both modes; full-request failed at 8192 (1.0034/1.0032). Prefill/TTFT
changed by at most 0.04%; no result supported improvement. Gate capacity and
provenance verification were NOT VERIFIED. Reject as default: keep both flags
opt-in with default `window`; claim no gain.

## FC dispatch correction

The failed Linux build receipt is `/home/ndizazzo/dev/mesh/worktrees/optimization-q8-attention-build-20261013.SLwaVS/evidence/task-exit.json`, `rc=101`. `native-check.log` reported `E0425` at `launch.rs:242` because production `run_device_input` called test-only `device_schedule`. The owned processes stopped; GPU and services were untouched.

The source correction uses process-fixed `crate::kernels::mtp_q8_prefill_schedule::current()?.fc_launch(request.tokens)?` before CUDA allocation, then selects `selected.entry` and launches `selected.grid`. It retains five arguments, block `[256,1,1]`, and shared memory `0`. Default window dispatch and T1..5 behavior are unchanged; opt-in R64T128 is admitted only for T6..2048. The parent has since run registered reference host tests, but no fresh successful native build or GPU FC qualification exists. Native rerun and GPU gates remain pending.
