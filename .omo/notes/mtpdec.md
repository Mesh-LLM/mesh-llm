# MTP draft-decode delivery

Offline gates passed. Candidate GPU correctness and timing are NOT RUN because
GPU0 is prohibited for this helper. No GPU command or GPU lock was used.

## Files and integration

- `.omo/notes/mtpdec.patch`: 9 files, 304 insertions, 22 deletions, based on
  `40bf99b2637bb995298ed74c6b89afc9c837f71f`. `git apply --check` passes on both
  pristine HEAD and the shared working tree with the other helper edits.
- `.omo/notes/mtpdec-run.sh`: parent-only GPU lock first, required fresh
  `EVIDENCE_ROOT`, 16 independent operator cases off/on, then seven alternating
  BF16 MTP4 pg19-8k pairs, 256 outputs, capacity last in the CLI. Preserves raw
  IDs, rounds, accepted counts, verify/draft/teacher ms per round, and checks
  pairwise ID and acceptance equality. Shell syntax check passed.
- `.omo/notes/mtpdec-attribution.sh`: CPU-only SQLite reproduction, executed on
  Carrack. Exact names, counts, dimensions, timestamps, trace hashes, and report
  counters are retained in `.omo/notes/mtpdec-gates/attribution.log`.
- `.omo/notes/mtpdec-gates.sh`: exact isolated build recipe.
- `.omo/notes/mtpdec-gates/`: fmt, tests, Clippy, host, PTX, ptxas, resources,
  and attribution logs.

Only these delivery artifacts were written in the shared workspace. Candidate
source edits live in the isolated archives and patch; the index is untouched.
No commits. No verify-attention or MTP_Q8_FC_PREFILL edits. The one change in
`speculation/bench.rs` only adds `mtp_draft_decode` to the execution report.

Carrack bundle: `/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-mtpdec-gates/`.

```text
xtask     0290b1afdaf248a7f8d0935c32fdfcd5c368a53dd41581ff4494affed94f8c35
probes.ptx 91990ac9a9fd63b1af0b81c9d0871b26c93093b7431d187ad76bf77c36c90133
```

Bash LSP was unavailable; bash -n passed for all three scripts. Cargo gates
completed with exit 0; pre-existing manifest warnings remain in the logs.
The library run had 1831 passing tests and one pre-existing ignored test.
PTX assembly passed with CUDA 13.4.92. All three candidate entries have 47
registers, 17408 shared bytes, one barrier, zero stack, and zero spills, matching
their C4 baselines. No runtime speed or quality qualification is claimed.

## Findings and design

# MTP draft decode: corrected attribution and live-column candidate

Base: `40bf99b2637bb995298ed74c6b89afc9c837f71f`. NInfer source:
`2c94555b8a74c3feff25df8a50b767c22961e559`. Carrack, RTX 5090,
CUDA 13.4 trace, Rust nightly-2026-09-25, `sm_120a` offline build.
GPU execution of this candidate is NOT RUN. GPU0 belongs to the parent.

## The 0.67 ms comparison is not a draft-decode gap

The archived `evidence/parity4-20261025/verify-attribution.py:86-89` assigns
every NInfer `q8_a16` kernel to `head / lm`, but assigns our Q8 FC/projections
to `mtp draft-specific`. NInfer's Q4 proposal GEMV falls into `other`, while
our Q4 head falls into `head / lm`. Comparing those family totals is invalid.

The old our-side window `[74959677754, 76773584655]` also includes draft
prefill: four FC launches at grid `[320,410]`, 23.366045 ms, and eight K/V
launches at grid `[64,410]`, 4.600031 ms. Together they add 0.285368 ms/round
when incorrectly divided by the 98 decode rounds. The final two-token draft
prefill forward adds another five Q8 projections and one Q4 proposal head.

Corrected our window starts after that proposal's `greedy_bf16_finish`, at
`74998054677`, before the first M1 recursive draft launch. It retains 388
Q4 heads, matching the report's 388 drafted tokens. NInfer's existing window
`[8217388036, 9728574903]` retains 360 Q4 heads over 90 rounds. It executes
four proposals per round, including unused final-tail proposals; its report
counts 354 drafted tokens. These counts must not be silently equated.

Sources, all existing immutable SQLite files under `/data/parity4-evidence-20261025/`:

- `ours-nsys-verify-mtp4-8192-20261029-DxJYXx/bf16.sqlite` and adjacent JSON.
- `ninfer-nsys-node-mtp4-8192-20261029/bf16.sqlite` and adjacent JSON.
- `ninfer-nsys-mtp4-8192-20261029/` is the earlier graph-envelope capture;
  use the node capture above for complete kernel counts.

| Logical operation | NInfer calls | NInfer ms/round | Our calls | Our ms/round |
| --- | ---: | ---: | ---: | ---: |
| Q8 FC K10240 | 430 | 0.170650 | 316 C4 + 72 C8 | 0.161462 |
| Q8 QKV K5120 N14336 | 360 | 0.196063 | 316 C4 + 72 C8 | 0.221811 |
| Q8 attention output K6144 | 360 | 0.090611 | 316 C4 + 72 C8 | 0.094589 |
| Q8 gate/up K5120 N34816 | 360 | 0.465847 | 316 C4 + 72 C8 | 0.474610 |
| Q8 down K17408 | 360 | 0.236522 | 316 C4 + 72 C8 | 0.252375 |
| Q8 teacher K/V SIMT | 106 + 34 | 0.011051 | included in full teacher QKV | included above |
| Q8 total | 2010 | 1.170743 | 1940 | 1.204847 |
| Q4 proposal head K5120 N131072 | 360 | 0.853942 | 388 | 0.859460 |
| Q8 plus Q4 | 2370 | 2.024685 | 2328 | 2.064307 |

The matched projection/head difference is **0.039622 ms/round**, not 0.67.
The old 1.516186 family includes plumbing and draft prefill, while the quoted
0.853942 is only NInfer's proposal head. The remaining QKV/down per-call
difference is real in this one trace, but not a repeated speedup estimate.

## Precision, bytes, launches, and fusion

Both engines read `/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer`.
Draft FC/QKV/attention-output/gate-up/down use signed Q8 with G32 FP16 scales
and `row_split_k128_v1`. The proposal head is Q4 G64 FP16. Our loader checks
these contracts in `native_mtp_views/selection/planes.rs:17-30` and
`selection/proposal.rs:13-26`. NInfer `models/qwen3_5/load/mtp.cpp:5-15`
binds the existing input projection and full-attention block;
`load/text.cpp:118-133` binds `proposal/head`. `models/common/bindings.cpp:18-57`
and `artifact/binder.cpp:32-55` retain artifact references rather than
requantizing. The executed Q8 and Q4 entry names corroborate those bindings.
There is no load-time Q8-to-Q4 draft conversion to replicate.

Q8 projections read 1.0625 bytes per weight including scales; Q4 reads
0.53125 bytes. They are different matrices, not alternate precisions for one
matrix. Requantizing the draft block would be CHANGED arithmetic and would
not reproduce this NInfer path.

Both sides launch five projections for a full draft forward and a separate
Q4 head. NInfer teacher cache updates use FC plus K/V-only SIMT while ours
can run the full teacher block. Different acceptance and teacher work affect
counts; use the report's rounds and phase times, not only total kernel time.
No missing fused Q4 head/argmax explains the quoted gap.

## Candidate: exact live-column staging

`MESH_SPECIALIZE_MTP_DRAFT_DECODE=off|on`, default off, process-fixed and
rejecting unknown values. On selects three new M1 entries for QKV, attention
output, and down. FC, gate/up, Q4 head, multirow teacher, prefill FC, and verify
attention are unchanged. The execution report includes `mtp_draft_decode`
with selector, scope, and selected kernel names.

NInfer `ops/linear/kernels/q8/q8_a16_sliced_k_mma.cuh:99-145` stages only
live activation columns under `RuntimeActive`. Its traced QKV, attention-out,
and down instances select that mode. Our original staging writes all eight
columns each K iteration, zero-filling seven for M1. The candidate initializes
all columns on the first tile, then copies only the live column. This retains
defined zero operands for discarded MMA columns rather than reading
uninitialized shared memory. It saves 504, 616, and 1848 per-warp 16-byte
zero-fill instructions for K5120, K6144, and K17408 respectively across the
remaining iterations. It changes no weight bytes or global activation loads.

Arithmetic is EXACT by construction: code and scale staging, MMA operands
for live columns, G32 FMA sequence, K split, cross-warp reduction, and BF16
rounding are unchanged. The same single shared slot is used. Inactive columns
stay initialized because their slots are never overwritten and reduction
scratch is used only after the last consume. CTA barriers remain unchanged.

The independent reference is `reference/native_mtp_q8_projection.rs`.
`native-mtp-q8-projection-resident-check` uses that reference for both selector
values. The established bound is exact BF16 equality on every row for two
bounded dense input patterns and both poisoned-output repeats, not an expanded
floating-point tolerance. The parent script runs all 16 cases off/on before
seven alternating BF16 MTP4 pg19-8k pairs, each with 256 output tokens.
Miri cannot execute NVPTX inline assembly; GPU oracle and sanitizer results
remain required before promotion. No throughput or quality claim is made.

## Offline validation

Fresh archive of the base revision at
`/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-mtpdec/`, own
`tmp/target-mtpdec`, holding `/tmp/mesh-specialize-build.lock` for every Cargo
invocation. No GPU or GPU lock was touched.

- `cargo fmt --all --check`: PASS.
- `just with-lld cargo test -p mesh-specialize --lib`: PASS, 1831 passed,
  0 failed, 1 pre-existing ignored test.
- `just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings`: PASS.
- Release xtask and NVPTX build from `inputs/headbundle2.sh`: PASS.
- CUDA 13.4.92 `ptxas -arch=sm_120a -v`: PASS. All three live entries and
  their C4 baselines use 47 registers, 17408 shared bytes, one barrier,
  zero stack bytes, zero spill stores, and zero spill loads.
- Cargo emits pre-existing manifest warnings, including unused workspace
  dependency and redundant homepage fields. No source warning was suppressed.

Runtime bundle and full logs are in sibling `helper-mtpdec-gates/`.
Parent deliverables `.omo/notes/mtpdec.md`, `mtpdec.patch`, `mtpdec-run.sh`,
and `mtpdec-gates/` retain the final resource evidence and validation status.
