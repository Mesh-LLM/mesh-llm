# Native MTP independent stem diagnostic

## Scope and admission

This increment observes the existing native forward stem rather than introducing
a second implementation. It checks embedding gather, embedding and hidden norms,
and embedding-first FC input packing independently. Inputnorm comparison against
captured FC words is conditional stage evidence, not an independent FC-to-norm
qualification. Norm agreement refers to the Rust scalar reduction schedule, not
the pinned Ninfer BF16-pair reduction and `rsqrtf` schedule.

Native MTP admission remains CLOSED. Source arithmetic qualification, complete
native MTP execution, quality and throughput are not established by this check.
The original thresholds and exact state comparisons remain unchanged.

## FC arithmetic blocker

The real FC port uses two BF16 K16 MMAs per group, eight splits, 40 scaled FP32
FMAs per split, and a final reduction whose longest path has four additions.
PTX does not specify a quantitative internal MMA rounding-error bound or fully
specified subnormal behavior. Exact input products do not supply that contract.
The independent scalar reference disclaims tensor-core bit identity; its FP64
mathematical summation bound is not a GPU tolerance.

FC certification therefore remains `unresolved_arithmetic`. No observed GPU
agreement, assumed scalar FP32 summation order, or widened tolerance can close
that gap. End-to-end inputnorm qualification requires independent certified
expectations for all 5,120 FC words of each row.

## Pre-increment control failure

The original checker was run at clean source
`8ae2b06388482686c460812b1081d4614586989a`, before deploying the increment.
See [retained control](../evidence/native-forward-control-20261002-a/report.json).
It exited 1. N1..4 and recursive depth1/4 consistency cases passed, but the
nonrecursive N5 whole-versus-serial partition comparison failed on one byte in
`mtp.attention.k`, offset 71,156 of 81,920 bytes. The same difference survived
the partition continuation. Full hidden words, the 131,072-word shortlist,
proposal remap, cursor and V state matched in that comparison. Repeated whole
N5 execution matched itself. This is a retained pre-existing state failure,
not a pass and not evidence of independent native arithmetic.

Control identities:

- Executable: `01935c6e3f7c7049f21c373b393effeea44613a5ac607a37e0bdd36d1d47a925`.
- PTX: `87e6f16e4096c1a2e130b75a07af25fc1e0ab1cd3bf23cfdd44d08fffab5c848`.
- Fixture: `c5a18c194df1cde101455a3b0167097962c8c81c76e6502593c79e4044f7806f`.
- Artifact: `74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82`.
- Report: `7ee7347dab0908427acb181abec54a32708123f6cdc68bf431ed7eeeab5cc4bd`.

## Environment and reproduction

Carrack GPU0 is the RTX 5090, SM120, UUID
`GPU-80ded6bd-1a89-2628-3d94-902187dbab1d`, driver 615.71.09. GPU1 is excluded.
The retained fixture has 32 prefix rows, five target tokens, three continuation
tokens and capacity 40. Trials use the original single-file v3 artifact.
Profiles are cleared first, then stream execution, exact FP8, baseline NVFP4
and exact attention are selected. See the retained command, profile, device,
clock, source and hash records. These are correctness diagnostics, not timings.

The older Carrack checkout had divergent history, so a detached worktree at
`/home/ndizazzo/dev/mesh/worktrees/ninfer-stem-20261002` was used. The original
remote checkout and the unrelated local main checkout were not changed.
Builds use Just serially. PTX uses the retained isolated nightly-2026-09-25
toolchain with `sm_120a`; the rebuilt control PTX matches the local rebuild.

Both authorized user units were initially active. The exclusive trial installed
cleanup traps before stopping them, restored both to active, and confirmed
Ninfer health at `http://127.0.0.1:1235/health`. No unrelated job was stopped.

## Increment qualification

The shared stem observer is implemented. It uses the same embedding, hidden
norm, row-wise concatenation, FC and inputnorm sequence as native forward.
The FC launch now returns an owned buffer tied to its CUDA context, not to
temporary request/input borrows. Launch arithmetic and synchronization are unchanged.
No device code or PTX site changed; the rebuilt PTX hash is unchanged.
The tested Rust tree is preserved by commits `38eb29938` and `76e35785d` on top
of the control revision. Trial manifests match that tree exactly.

Four frozen cases cover T1/T5 with mixed BF16 inputs and actual normalized target
hidden rows. All five comparisons in each case have zero word mismatches and
zero nonfinite words in normal, memcheck and synccheck runs. The first four stages
are independent pre-FC evidence; the fifth checks inputnorm conditionally from
captured GPU FC words. Both gain comparisons distinguish `1+weight` from plain
weight. These results do not certify the Ninfer norm schedule or arbitrary FC.

| Trial | Stem diagnostics | Complete checker | Sanitizer |
| --- | --- | --- | --- |
| [Normal](../evidence/native-forward-stem-20261002-a/report.json) | 4/4 cases, 20/20 stage comparisons pass | FAIL, exit 1 | Not run |
| [Memcheck](../evidence/native-forward-stem-memcheck-20261002-a/report.json) | 4/4 cases, 20/20 stage comparisons pass | FAIL, exit 1 | 0 errors |
| [Synccheck](../evidence/native-forward-stem-synccheck-20261002-a/report.json) | 4/4 cases, 20/20 stage comparisons pass | FAIL, exit 1 | 0 errors |
| [Racecheck](../evidence/native-forward-stem-racecheck-20261002-a/run.log) | Empty report file | INCOMPLETE, timeout exit 124 after 2,400 seconds | No summary; NOT PASS |

The three completed candidate reports reproduce the control's exact K-state
failure, including byte offset and both hashes, in whole-versus-partition and
partition-continuation phases. Nothing was ignored or relaxed to make the checker
pass. Its root `all_passed` remains false, as do all admission/arithmetic/timing
claims. FC remains `unresolved_arithmetic`, with zero independently certified words.

Candidate identities:

- Executable: `5a4b5076c9696bb773233f9c0bec32b842c48aa01f3cb2900f823b5fceb093a9`.
- Normal report: `793d9ec896d92414ebb8827c4d071f472edbec0a9b22c19f1b66e928575f19fa`.
- Memcheck report: `4f22460faf420b20d564032e450eab6458c332f99052cfe759b10d9e68e0a5e6`.
- Synccheck report: `a18622097311cc78b0a6445e34231136dde8fd827d4e67910fd3803d1fadb061`.
- PTX, fixture and artifact hashes are the control identities above.

Each trial retains commands, profiles, source patch and per-file hashes, executable
and PTX hashes, device clocks/process samples, exit status, initial/restored unit
states and health result. The [runner](../evidence/native-forward-stem-20261002-a/ninfer-stem-trial-20261002.sh)
uses a 32 GiB host-memory limit, no swap and a 2,400-second timeout. No timing
or throughput qualification was attempted. Racecheck's timeout is preserved.
The captured patch omits source additions that were untracked during the trials;
their hashes are retained in the manifests. Reconstruct the tested tree from the
committed source additions together with the patch, not from the patch alone.

Host gates pass: 446 macOS tests, host Clippy for crate plus xtask, Linux-target
crate Clippy and no-console-print. Native Linux tests pass 720 library and 26
validation tests; native Linux crate-plus-xtask Clippy and release tools build
also pass. Linux-only diagnostics are not covered by the macOS test count.
Retained Linux [test](../evidence/native-forward-stem-20261002-a/stem-linux-tests.log),
[Clippy](../evidence/native-forward-stem-20261002-a/stem-linux-clippy.log) and
[build](../evidence/native-forward-stem-20261002-a/stem-linux-build.log) logs include
the pre-existing unavailable-mold fallback to lld. Editor diagnostics cannot
validate unlinked Linux-only files; native and cross-target compilation did.

A final read-only code/evidence audit found no new blocking correctness,
owned-buffer lifetime or fail-open defect in the bounded diagnostic. It verified
the shared execution order, exact comparison extents and retained control failure.
This preservation audit does not approve complete native-MTP qualification.

Next bounded work should isolate the N5 K-state divergence without loosening exact
comparisons, and complete racecheck coverage. Source-faithful arbitrary-activation
FC and norms still need an independent arithmetic contract. Draft acceptance,
target verification, rollback/EOS recovery, whole-model quality and matched
accepted-token throughput remain open. Native MTP admission remains CLOSED.

## N5 K-state divergence isolated (2026-10-05)

The single differing K byte (offset 71156 of 81920, row 34, head 2, channel 250,
outside RoPE) comes from the QKV projection schedule, not from a defect. T1 runs
`native_mtp_q8_projection_qkv_c4` with 8 split warps and direct scales. T5 runs
`qkv_c8` with 4 split warps and shared scales. The FP32 association differs, so
one BF16 word can round differently. Rows 2 to 4 replay T1 serially, so only N5
crosses schedules. K norm, RoPE and append do not depend on row count. Pinned
NInfer `src/ops/linear/q8/shapes/n14336_k5120.cu` makes the same 8-warp versus
4-warp split, so it does not promise T1/T5 bit identity either.

A diagnostic build switched T5 QKV to 8 split warps in both the host table and the
PTX entry, then reran `native-mtp-forward-check` on the retained fixture.
Every consistency case passed, including whole-versus-serial N5 and its
continuation (`all_passed` true, exit 0). All four admission flags stayed false.
The change was reverted and is not committed. Evidence, with diagnostic
PTX/xtask hashes, is in
[native-mtp-kstate-diag-20261005](../evidence/native-mtp-kstate-diag-20261005/report.json).

The checker's exact whole-versus-serial requirement across different projection
schedules is stronger than either implementation guarantees. A future check should
keep exact repeat and same-schedule comparisons and compare T5 against T1 with an
independent K oracle under contract-derived bounds. Admission remains CLOSED.

## K-only cross-schedule oracle failed (2026-10-05)

A worker added a check that kept repeat and same-schedule comparisons exact and
allowed differing whole-versus-serial N5 K words only when each GPU word matched a
host recomputation of its own schedule (split4 shared scales or split8 direct
scales, then 1+w norm and RoPE). Local gates and Carrack tests passed (803+27).
The GPU run `kcheck-20261005-a` (xtask 95eb0965, PTX 5ab84735) still failed: the
pre-QKV input rows were identical and K now matched, but `mtp.attention.v` differed
by one byte at offset 67040, and row-5 hidden (702 of 25,600 words) and shortlist
(55,542 of 131,072) differed in the partition phase. Proposals still agreed. The
fixture target hidden changed since October 2 because later prefill defaults feed
`Engines.prepare`, so the same QKV split-schedule rounding now lands in V and flows
into row-5 attention.

A K-only oracle cannot qualify this comparison. A valid check has to cover the
whole QKV output and its downstream effects, or compare T5 against an independent
T5-schedule reference instead of serial T1. The code was not committed; its patch
and untracked files are retained with the report in
[native-mtp-kcheck-20261005](../evidence/native-mtp-kcheck-20261005/). Native MTP
admission stays closed.

## N5 schedule-aware check (2026-10-05)

The forward check now labels the two N5 phases that compare a T5 whole step
against serial T1 rows (`whole_vs_serial_partition` and `partition_continuation`)
as cross-schedule. Those phases gate structure only: no errors, the expected
`past` on both sides, and each side's proposal row and mapped token matching its
own selection. Their differing state and hidden words are still recorded, not
gated. Rows 1 to 4 compare serial T1 against serial T1 and stay exact, as do the
repeat and repeat-continuation phases and both recursive depths. NInfer uses the
same 8-warp versus 4-warp QKV split for M<=4 and M<=8, so whole-versus-serial bit
identity across that boundary is not an invariant either runtime keeps. Report
schema 2 adds `cross_schedule_basis`.

Trial `n5check-20261005-a` (xtask d096743a, PTX 5ab84735, same fixture) exits 0
with `all_passed` and `consistency_all_passed` true and the stem diagnostic
passing. The four admission flags stay false. This check proves structural
consistency, not arithmetic correctness of T5: an independent T5-schedule
reference is still missing. Evidence:
[native-mtp-n5check-20261005](../evidence/native-mtp-n5check-20261005/).
