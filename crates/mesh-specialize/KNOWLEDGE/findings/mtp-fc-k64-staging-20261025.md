# FC-only K64 staging candidate

Status: implemented Rust source, default off, NOT COMPILED and GPU NOT RUN.
Parent checkpoint update: PTX and host/Linux checks compile. Carrack focused FC
operator gate passed the exact dense dyadic fixtures at T6/127/128/129/2048,
poisons/repeats/guards, and old-R64T128 bit comparison. JIT resources are 102
registers, zero local bytes and 21,504 static shared bytes. Two reversed-order
8K/16-output model pairs are negative: draft prefill 1.3758 of window control,
request wall 1.0140, identical short IDs. Keep default off and do not recommend
this schedule. Memcheck/synccheck pass, zero errors. Racecheck intentionally
stopped at the early checkpoint and remains unqualified. See `../evidence/followup-20261025/`.

No performance or quality claim. No Cargo, build, GPU, service, commit, or
remote write occurred in this lane. The shared checkout's unrelated evidence,
including `stream-control-comparison-20261018`, was not edited.

## Evidence and cause

Read the complete local `AGENTS.md`, `KNOWLEDGE/README.md`, `PLAN.md`, and
`KNOWLEDGE/findings/mtp-draft-prefill-wide-q8-20261022.md` before editing.
The old paired-wide result remains negative, including its failed K tolerance.
No tolerance was changed here.

Read-only SSH to `carrack.patio51.com`, repository
`/home/ndizazzo/dev/oss/ninfer-dev-2c94555b`, confirmed HEAD
`2c94555b8a74c3feff25df8a50b767c22961e559`. Inspection used `git show` and
`git grep` against that exact revision, not a moving working tree:

- `src/ops/linear/projection/q8/shapes/n5120_k10240.cu` selects sliced
  schedules through 48 tokens, then `launch_q8_a16_mma_r64_t128`.
- `src/ops/linear/kernels/q8/q8_instances.cuh:22` instantiates
  `Q8A16MmaSchedule<64,128,64,64,16,2,2,...PingPong,...>`.
- `src/ops/linear/kernels/q8/q8_a16_mma.cuh:185-218` dequantizes scaled
  weights to BF16. Lines 220-240 stage operands with cp.async and issue the
  next stage before consumption. Lines 243-282 load weight fragments outside
  the token-fragment MMA loop and pipeline K fragments.

No C++ source was copied into this repository. NInfer's scaled-BF16 weight
arithmetic is deliberately not adopted. This candidate borrows only the bounded
K staging and invariant-fragment reuse ideas.

Our existing R64T128 has 320 serial G32 staging rounds, each with two CTA
barriers. Its `consume` repeats the same signed code pair conversion for each
of eight token fragments. Wider row reuse alone therefore retains 640 barriers
and repeated weight conversion/shared loads. At the caller level, the old wide
flag also forces paired KV, preventing attribution to FC alone.

## Candidate and selector

```sh
MESH_SPECIALIZE_MTP_DRAFT_PREFILL_WIDE_Q8=off
MESH_SPECIALIZE_MTP_Q8_KV_PREFILL=window
MESH_SPECIALIZE_MTP_Q8_FC_PREFILL=r64t128-k64
```

The process-fixed existing FC parser accepts the new explicit value. Absent
selection still means `Window`; `window` and `r64t128` retain their entries.
Rows 1..5 retain C4/C8. Rows 6..2048 select
`native_mtp_q8_fc_r64t128_k64`, grid `[80,ceil(T/128),1]`, block `[256,1,1]`.
KV selection is independent. The legacy paired-wide flag, if explicitly on,
still overrides both selectors with its historical `Choices::WIDE`; keep it off
for this experiment.

The existing compiled module already includes `native_mtp_q8_fc_r64t128` via
`kernels/nvptx/probes.rs`; the new exported entry lives in that same module.
No broad registry or compilation-root change is needed. The semantic FC launcher
logs the actual selected entry, grid and token count with `tracing::debug!`.
Existing per-launch event attribution can also report the actual kernel name.

The new entry stages two disjoint G32 slots before consumption. Each slot uses
the unchanged loader and layout: 2048 code bytes, 8192 activation bytes and
256 decoded-scale bytes. It consumes group `2*p`, then `2*p+1`, for p=0..159.
This reduces CTA barriers from 640 to 320. It is synchronous bounded K64 staging,
not an asynchronous cp.async pipeline. There is no load/compute overlap claim.

Within each group, the two four-register K16 weight fragments are converted once
and reused across eight token fragments. Source-level signed-pair conversions
per lane/group fall from 64 to 8. The compiler might already hoist some old
loads; emitted SASS must establish the actual instruction change.

## Arithmetic and safety contract

EXACT relative to the old R64T128 entry by source arithmetic order, pending
GPU bitwise verification. Each output still performs two BF16 m16n8k16 MMAs
starting from FP32 zero per G32, followed by one explicit FP32 scale FMA.
Groups ascend 0..319; final BF16 conversion is unchanged. There is no split-K,
scaled-weight BF16 rounding, or reassociation. Relative to default Window this
remains CHANGED because Window uses sliced-K reduction. Existing independent
`reference/native_mtp_q8_fc_r64t128.rs` is still the logical oracle; scalar
FP32 is diagnostic and not a tensor-core bit-identity oracle.

ABI is unchanged: four pointers for complete signed-i8 codes `[5120,10240]`,
FP16 scales `[5120,320]`, BF16 input `[T,10240]`, BF16 output `[T,5120]`, then
one u32 token count. No repack, allocation, scratch, padding or shared host API
change. sm80+ required. Static shared memory is 20992 bytes versus 10496;
dynamic shared memory is zero. Each thread retains 32 output FP32 accumulators
plus eight reused weight registers and temporaries. Actual registers, spills,
occupancy, driver, clocks and timings are not measured.

Every thread stages both groups and executes both barriers in every pair.
Slot bases differ by 10496, which is 16-byte aligned. The original live-token
mask precedes input pointer formation and explicitly stages inactive zeros.
The post-consume barrier prevents either slot being overwritten while another
warp consumes it. Existing unique output ownership and masking are reused.
Primary unsafe risks are shared data races, uninitialized reads and bounds;
Miri cannot execute NVPTX assembly. Compute Sanitizer is the required device
check, not a claimed Miri substitute for unrelated host unsafe code.

Only new PTX site: `instructions::base_k64`, `.shared .align 16 .b8
fc_r64t128_k64[20992]` plus `mov.u64`. All other instructions reuse existing
inventory sites. Parent owns `KNOWLEDGE/asm-inventory.md` and should add this
allocation site and entry before integration. `kb: this findings note`; parent
owns the knowledge index and plan updates.

## Validation performed and parent commands

Two nearest pure schedule tests were added. They exercise all T1..2048 for
FC-only selection, unchanged small-row dispatch, full/tail grid coverage and
window KV, plus independent explicit paired-KV selection and invalid extents.
They are not source-string tests. No new arithmetic reference is necessary for
unchanged R64T128 arithmetic. Existing reference fixtures remain applicable.
Tests have NOT RUN under the lane's no-Cargo restriction.

Rustfmt parsed all five changed Rust files successfully with no file writes:

```sh
rustfmt --edition 2024 --config skip_children=true --emit stdout \
  crates/mesh-specialize/kernels/nvptx/native_mtp_q8_fc_r64t128.rs \
  crates/mesh-specialize/kernels/nvptx/native_mtp_q8_fc_r64t128/instructions.rs \
  crates/mesh-specialize/src/kernels/mtp_q8_prefill_schedule.rs \
  crates/mesh-specialize/src/kernels/mtp_q8_prefill_schedule/tests.rs \
  crates/mesh-specialize/src/kernels/cuda/native_mtp_q8_fc_operator/launch.rs >/dev/null
git diff --check
```

Both exited 0. A strict rustfmt check first failed on pre-existing child
`staging.rs` formatting and mixed autoformatter import ordering. This is not a
clean formatter gate. LSP/type checking was not invoked because it may trigger
Cargo. Parent should format with the canonical toolchain and run serially:

```sh
MACOSX_DEPLOYMENT_TARGET=26.0 just with-lld cargo test -p mesh-specialize --lib mtp_q8_prefill_schedule
MACOSX_DEPLOYMENT_TARGET=26.0 just with-lld cargo test -p mesh-specialize --lib native_mtp_q8_fc_r64t128
MACOSX_DEPLOYMENT_TARGET=26.0 just with-lld cargo check -p mesh-specialize
MACOSX_DEPLOYMENT_TARGET=26.0 just with-lld cargo clippy -p mesh-specialize --all-targets -- -D warnings
just no-console-print
just specialize-ptx
```

Focused GPU gate needs parent-owned harness integration: direct-launch the new
entry beside old R64T128 on identical packed planes at T6/127/128/129,
255/256/257, 2047/2048. Require bit-identical full FC output, exact active-sized
input/output allocations, two output poisons and unchanged guards. Reuse the
existing exact dyadic signed/scaled/RNE fixtures and independent selected-row
oracle. Add real-weight arbitrary stem inputs. Record compiled static shared
20992, register count, spills and all module/source hashes. Run those cases
under memcheck, synccheck and racecheck, with complete summaries.

The existing `mtp-draft-prefill-wide-check` hardcodes `Choices::WIDE` and does
NOT test this candidate even when the new environment selector is set. The
existing synthetic FC trial also hardcodes the old entry and 10496 resource
contract. Do not report either unchanged command as candidate qualification.
Parent owns adapting that batch harness, outside this lane's allowed paths.
Keep its K/V numerical bounds unchanged for the isolated FC-only comparison.

For model timing, use fresh processes and explicit selectors, e.g. after parent
builds on its approved GPU checkout:

```sh
env MESH_SPECIALIZE_MTP_DRAFT_PREFILL_WIDE_Q8=off \
  MESH_SPECIALIZE_MTP_Q8_KV_PREFILL=window \
  MESH_SPECIALIZE_MTP_Q8_FC_PREFILL=r64t128-k64 \
  MESH_SPECIALIZE_SPECULATION=mtp4 \
  ./target/release/xtask specialize qwen-model-bench \
  --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
  --tokens @PROMPT_IDS --output-tokens 256 --repetitions 1 \
  --ptx PTX_PATH --device 0 --capacity 40960 --output NEW_REPORT
```

Alternate seven pairs against `FC_PREFILL=window`, then separately against
`r64t128`, keeping every other control fixed. First use per-launch prefill
attribution to verify the entry really executed; do uninstrumented timings
separately. Check draft cache/acceptance, greedy tokens, graph/eager recovery,
quality and combined draft+teacher/full-request time. More shared memory and
register lifetime can reduce occupancy or spill, and synchronous loads remain
a bottleneck. Reject the candidate if these gates fail; do not promote it from
barrier count, token identity or synthetic timing alone.
