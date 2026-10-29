# Canonical shared-weight FP8 projection

Status, 2026-10-25: inactive source candidate and callable standalone operator
authored. No compilation, tests, GPU runs, sanitizer runs, or timing executed
by this worker. Resource cost and speedup remain unproved. Existing ordinary
source, PTX, registrations, and runtime selection were not edited.

## Mechanism and source argument

`kernels/nvptx/fp8_a16_shared_tokens.rs` exports `fp8_a16_shared_t1` through
`fp8_a16_shared_t5`. Each specializes a const token capacity. The natural grid
is `[ceil(N/16),1,1]`, block `[256,1,1]`, zero dynamic shared bytes. One warp
still owns the same two channels as ordinary M1. It loads two eight-byte E4M3
packs per lane per 256-value phase, decodes them, and applies the values to
separate named token accumulator fields. No token-indexed local array or
runtime token loop exists in the device mainloop.

The arithmetic authority is the unchanged `fp8_a16_decode.rs`, derived from
NInfer e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d,
`src/ops/linear/fp8/fp8_a16_gemv.cuh`. The new module minimally duplicates its
private vector loads, E4M3 conversion, BF16 unpacking, and accumulate-row
assignment. `fma_rn`, `warp_rows`, `Accumulators`, and `store_projection` are
reused directly. It adds no independent host decoder.

For each token/channel/lane, the phase offset is `phase*256 + lane*8`.
The four weight pairs feed chains 0/1, 2/3, 0/1, 2/3, respectively. Two
ascending phases per loop and a final odd phase match ordinary dynamic K.
Token interleaving adds no operation to another token's dependency chain.
The reused epilogue adds chains to positive zero in order 0,1,2,3; performs
shuffle-down additions at 16,8,4,2,1; multiplies the represented BF16 scale
with `mul.rn.f32`; writes raw FP32; then performs BF16 RN conversion.
No tolerance can admit a different raw or rounded bit.

Weights for a second channel past N clamp to N-1 exactly as ordinary M1;
stores remain guarded. Excess channel warps return uniformly. Excess Y/Z
CTAs return before memory access. For capacity C, `1 <= tokens <= C` is
required; inactive slots guard both pointer formation and loads/stores.
All participating lanes take the same active-token branch before shuffles.
No shared memory, barrier, split-K sum, or inter-token reduction is added.

These are source invariants, not generated-code or hardware proof. Weight
loads are non-pure inline assembly to prevent token-wise rematerialization.
LLVM can still choose different register allocation and instruction scheduling;
PTX/SASS inspection and actual ordinary-control comparison are required.

## Host operator and disproof coverage

`src/kernels/canonical_fp8_shared.rs::check(ptx, device)` calls
`cuda/canonical_fp8_shared_trial.rs::run` on Linux and errors elsewhere.
The shape resolver reuses the canonical row-lift contract, bounds dense plane
byte counts, and returns a single token-sharing channel grid.

The operator resolves the actual unchanged `fp8_a16_decode` symbol and launches
it T times with rebased token planes. It compares all channels in both raw FP32
bits and BF16 bits with one selected shared entry. The 535 original canonical
cases are retained: five K values, seven tail/channel counts, three patterns,
T1..5, plus N6144/10240 K5120 at all T. Ten extra N17/K5120 cases test every
capacity with each smaller positive active width. Total authored coverage is
545 cases and 1,090 poisoned/reversed variants, not executed results.

Each allocation has 256-byte aligned guards and six token slots. Poison changes
from 0xff to 0xa5 between variants, active inputs reverse, and inactive input
suffix bytes change independently. All input/weight/scale bytes, output guards,
and unused slots must remain unchanged. Every active word must be written and
finite, with BF16 matching RN of raw. Candidate outputs must reverse exactly
between variants. Extra X and Y CTAs exercise channel and CTA exits. Z exit is
source-reviewed but not explicitly overlaunched by this trial.

The existing public `canonical_fp8_rows::reference` supplies fixtures, FP64 dots,
BF16 rounding, and the unchanged SIMT bound. At most 17 channels per token get
FP64 checks; GPU bit comparisons cover every channel. Both GPU controls and
candidate must meet the oracle. Largest correctness matrix is 52,428,800 bytes;
cases release GPU allocations before proceeding. Five global/shared resources
are reported individually, not inferred from the row-lift's 40-register result.

Six authored pure tests cover grid, invalid/overflow dimensions, raw-only
corruption below BF16 resolution, BF16-only corruption, a wrong permutation
despite agreeing controls, and a valid reversed result. These live in the host
module and are available on non-Linux hosts after registration. No tests ran.

## Parent integration recipe

All changes below belong to the parent, not this worker's owned files.

1. Add `mod fp8_a16_shared_tokens;` beside `mod fp8_a16_decode;` in
   `kernels/nvptx/probes.rs`. Include the new device source in the existing PTX
   build dependency inventory. Keep ordinary source and retained ordinary PTX
   unchanged; compare normalized ordinary entries after rebuilding the module.
2. Add `pub mod canonical_fp8_shared;` in `src/kernels.rs` and
   `pub(super) mod canonical_fp8_shared_trial;` in `src/kernels/cuda/mod.rs`.
   The existing `canonical_fp8_rows` module must remain registered, since this
   operator reuses its public reference and ordinary/row-lift symbol constants.
3. Add standalone xtask branch `canonical-fp8-shared-check`, invoking
   `probe::run_probe(rest, mesh_specialize::kernels::canonical_fp8_shared::check)`.
   Use the existing probe's PTX hashing, create-new output, and `all_passed`
   failure gate. No environment selector or stream-forward change is needed.
4. Extend the parent-owned asm inventory with the vector weight/input loads,
   `%ctaid.y/z` guards, and copied FP8 conversion. Cite ordinary
   `fp8_a16_decode.rs` and `reference/canonical_fp8_rows.rs`.
5. On the pinned SM120 stack, build host and device using existing parent-owned
   recipes. Invoke the new probe with `--ptx PATH --device ORDINAL --output NEW_FILE`
   in that order. It must contain ordinary, row-lift, sliced-W16 and all five new
   shared entries. Missing symbols fail rather than substitute a control.

Device ABI for every shared entry, in exact order: `input:u16*`, `weight:u8*`,
`scale:u16*`, `out:u16*`, `raw:f32*`, `n:u32`, `k:u32`, `tokens:u32`.
Choose entry capacity equal to T for normal comparison/timing. Larger capacities
accept smaller positive T only to exercise inactive slots. Inputs are dense
BF16 `[T,K]`, immutable weights finite E4M3FN `[N,K]`, scales finite BF16 `[N]`,
outputs disjoint BF16 and FP32 `[T,N]`. Input alignment is 16 bytes, weight
alignment 8 bytes, scales/output element aligned. K is positive and divisible
by 256; N is positive; pointers remain live and disjoint until completion.

## Measurements and gates, all unrun

Only after all exact operator cases pass, the trial records actual CUDA events
for N/K = 10240/5120, 6144/5120, 5120/6144, 17408/5120 at T1..5.
Each event measures 32 projection groups, repeated in seven alternating-order
batches. Four controls are unchanged ordinary T separate launches, canonical
row-lift, sliced W16, and the matching shared specialization. Reports retain
all event samples, medians, shared/control ratios, and each function's actual
register/local/shared/max-thread resources. Ordinary is never slowed to make
the candidate look better. Sliced W16 is a speed reference, not a bit oracle.
Event batches follow the existing standalone timing convention; they include
any launch-submission gaps visible on the device timeline, not model latency.

Source accumulator storage is eight FP32 values per active token per lane,
up to forty at T5, plus decoded weights, activation temporaries and addressing.
No actual register count, zero-spill claim, occupancy, traffic counter, or
speedup can be proved here. Fewer source weight loads do not guarantee a win
against sliced tensor-core MMA. Parent must inspect PTX/SASS for scalarized
planes, no accidental local traffic, the intended weight-load reuse and chain
order; record resources for T1..5 and keep any negative result.

Parent gates still required: host diagnostics and warning-denying checks,
six pure tests, pinned NVPTX compilation, original ordinary PTX preservation,
545-case ordinary/raw/BF16/oracle probe, memcheck, synccheck, racecheck, and
the four-way real-shape event results. Source review was the only validation
performed by this worker. Miri cannot execute NVPTX inline assembly or CUDA
driver calls and was not invoked. No request-level identity, throughput,
default promotion, service, SSH, Cargo, child task, or commit is part of this slice.

## Status update, 2026-10-29

The first status line above describes the authoring worker's handoff only.
Later executed evidence, in order:

- 4c36a253ef: the shipped kernel is the single entry `fp8_a16_shared_tokens`
  (runtime token count, named-field accumulators, explicit `store_token`
  epilogue). 96 registers, 0 stack. 1070/1070 raw-FP32 and BF16 bit-identical
  against the ordinary per-token launch; 15-20% faster than
  `fp8_a16_token_rows` at 4-5 rows on three of four widths.
- dfb8b05e8d: request A/B, 7 pairs each, IDs and acceptance identical;
  BF16 request ratio 0.9604, FP8 0.9576.
- fb9755b26e: register-cap study. 80 registers (48 B spill) is fastest at
  N=6144, uncapped is fastest at N=10240/5120; 64 registers (spills) is
  rejected at roughly 2x slower.
- Per-width build: `fp8_a16_shared_tokens_r80` is the same `project` body
  behind a second entry, capped by `.maxnreg 80` in the PTX recipe
  (`just/specialize.just`). Selector `shared_fp8_build`: N=6144 uses r80;
  N=5120/10240/17408 use the uncapped entry; only 4-5 verify rows.
  ptxas: r80 80 registers, 48 B spill stores/loads.
  `canonical-fp8-rows-check`: all_passed, 1605 cases (535 x three candidates),
  report `/data/parity4-evidence-20261025/fp8-r80-operator/report.json`.
  Request A/B against the uncapped-only selector:
  `/data/parity4-evidence-20261025/fp8-r80-request-ab` (result recorded in
  `fp8-r80-request-ab.json` beside this note).
