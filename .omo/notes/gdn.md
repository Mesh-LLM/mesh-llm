# GDN verify preparation candidate

Base HEAD: `40bf99b2637bb995298ed74c6b89afc9c837f71f`.
Candidate: `MESH_SPECIALIZE_GDN_VERIFY_PREPARE=on`, default off.
Class: EXACT by arithmetic construction; GPU equality and performance unrun.
No git index operation, commit, CUDA context, GPU lock, or GPU0 command was run.

The implementation fuses Q/K normalization into the existing v2 record kernel.
It preserves the old state layout, arithmetic order, pre-state and rollback
records. The parent command is:

```bash
EVIDENCE_ROOT=/data/parity4-evidence-20261025/gdn-prepare-parent-20261030 \
  bash /home/ndizazzo/dev/mesh/worktrees/parity4-20261025/inputs/gdn-run.sh
```

Use a new evidence directory. The script takes `/tmp/mesh-specialize-gpu0.lock`,
runs the extended independent/bytewise operator check, then seven alternating
off/on pairs for each of BF16 and FP8 at MTP4, pg19-8k, 256 output tokens.
It fails on changed IDs or round counts and verifies actual selector use.

## Trace attribution

The original 0.85/0.64 bucket comparison is asymmetric. Our
`gdn_norm_gating_ninfer` was classified as recurrence while NInfer's
`gdn_control::norm_simt_kernel` was classified as control. Fold is also outside
target verify compute. Matched GDN totals are about 0.9003 versus 0.8872
ms/round BF16, including recovery. Record plus Q/K preparation is 0.4467
versus 0.3441 ms/round, the actual candidate opportunity.

Full saved names are abbreviated only in the table below; the following list
gives the exact NInfer names. All resource values are from SQLite, not inferred.
Local bytes/thread are zero for every listed kernel. Shared bytes are zero
except our Q/K norm 2,048, our norm/gating 1,024, and NInfer norm/gating 392.

| Kernel | BF16 calls | BF16 total ms | FP8 calls | FP8 total ms | Grid | Block | Registers |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| Ours `gdn_recurrent_ninfer_record_v2` | 4704 | 38.666908 | 4272 | 34.105755 | 48,1,8 | 32,4,1 | 56 |
| Ours `gdn_qk_norm` | 4704 | 5.108607 | 4272 | 4.850304 | T*16,1,1 | 256,1,1 | 23 |
| Ours `gdn_norm_gating_ninfer` | 4704 | 16.779518 | 4272 | 15.275935 | 48,T,1 | 512,1,1 | 40 |
| Ours `gdn_verify_conv_v2` | 4704 | 6.278976 | 4272 | 5.759200 | 160,1,1 | 64,1,1 | 40 |
| Ours `gdn_gated_rms_norm_ninfer` | 4704 | 4.485311 | 4272 | 4.006016 | T*12,1,1 | 128,1,1 | 24 |
| Ours `gdn_fold_batched_fma` | 81 | 16.910621 | 69 | 14.432032 | 48,48,1 | 128,1,1 | 40 |
| NInfer record | 4320 | 30.972576 | 3936 | 28.337310 | 48,1,8 | 32,4,1 | 72 |
| NInfer norm/gating | 4320 | 16.496797 | 3936 | 14.998559 | 48,3,1 | 512,1,1 | 54 |
| NInfer projected conv | 4320 | 11.875776 | 3936 | 10.857344 | 40,1,1 | 256,1,1 | 42 |
| NInfer gated norm | 4320 | 5.530016 | 3936 | 5.043968 | 60,1,1 | 128,1,1 | 32 |
| NInfer fold | 90 | 14.976928 | 82 | 13.711583 | 48,1,384 | 32,4,1 | 64 |

Ours has 98 BF16 and 89 FP8 rounds, NInfer 90 and 82. Every per-layer
operation therefore has 48 calls/round. Our fold has 81/98 and 69/89
calls/round; NInfer fold has one. Ours BF16 widths are 96 rounds at T5, one
at T4, one at T2. FP8 has 88 at T5 and one at T4.

Exact NInfer names:

```text
void ninfer::ops::detail::gated_delta_net::recurrent_record_kernel<(bool)1>(ninfer::ops::detail::gated_delta_net::RecordAccess<T1>)
void ninfer::ops::detail::gdn_control::norm_simt_kernel<(int)2, (int)512>(const __nv_bfloat16 *, const __nv_bfloat16 *, const __nv_bfloat16 *, const __nv_bfloat16 *, const float *, const float *, __nv_bfloat16 *, float *, float *, int, float)
void ninfer::ops::detail::<unnamed>::gdn_projected_conv_kernel<(int)10240, (int)2048, (int)2048, (int)6144, (int)0, ninfer::ops::detail::NoHistoryPublish>(const __nv_bfloat16 *, const __nv_bfloat16 *, const __nv_bfloat16 *, const int *, const long *, __nv_bfloat16 *, __nv_bfloat16 *, __nv_bfloat16 *, int, T6)
void ninfer::ops::detail::rmsnorm::rmsnorm_d128_bf16x2_kernel<(ninfer::ops::detail::rmsnorm::Epilogue)2, (int)128>(const __nv_bfloat162 *, const __nv_bfloat162 *, const __nv_bfloat162 *, __nv_bfloat162 *, long, float)
void ninfer::ops::detail::gated_delta_net::recurrent_fold_kernel<ninfer::ops::detail::gated_delta_net::FoldGeometry<(int)48, (int)16, (int)48, (int)10240>, ninfer::ops::detail::gated_delta_net::GdnReplayFoldKernelRows>(ninfer::ops::detail::gated_delta_net::FoldAccess<T1, T2>)
```

Query contract: open SQLite with `mode=ro`, join
`CUPTI_ACTIVITY_KIND_KERNEL.demangledName=StringIds.id`, use audited timestamp
containment, group by full name and grid/block/register fields, sum `end-start`.
The detailed finding records exact trace paths and windows:
`crates/mesh-specialize/KNOWLEDGE/findings/gdn-verify-prepare-20261030.md`.

## Technique decision

NInfer `replay/rtx5090/record.cu:11-40`, `replay/record_io.cuh:135-143`, and
`kernels/transition.cuh:78-88,116-161,222-245` show fused normalization,
register-resident 4x4 FP32 state per lane, and five ordered rows. No chunked
tensor-core or seven-stage recurrence is selected. NInfer's value-major state
loads are coalesced; our key-major state contract requires strided vector loads.
NInfer normalizes with a different sum tree and rsqrt, keeps beta FP32, and
scales query output after reduction. Copying that arithmetic would be CHANGED.

The candidate keeps the established normalization tree and exact sqrt/div,
BF16 beta, pre-scaled Q, state layout, and fold records. Removing the old
pre-state copy or final-state write without redesigning accepted-prefix
recovery would break the current contract. Neither is removed.

The rejected seven-stage projection is preserved and remains off. Its retained
trial is `/data/parity4-evidence-20261025/kernel-gap-t5-20261029-sTWpXK`.
It passed operators but ran 1.15-1.86x slower, using 86,016 bytes of shared
storage and W4 tiling. This candidate does not change projections or attention.

## Validation status

The candidate's GPU check is implemented, not executed by this helper. It
requires zero mismatches in final state, pre-state, output, raw output, delta,
key record, and decay record, plus guards. The independent FP64-dot reference
retains state tolerance 1e-5 and output tolerance 1e-4 for rows 1..5.
No tolerance was widened.

Gate logs and bundle are under
`/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-gdn-gates/`.
The source is a fresh HEAD archive under `helper-gdn/`; Cargo uses
`tmp/target-gdn`, PTX uses `tmp/target-gdn-ptx`, both under the build lock.
The first unrestricted device formatting check exposed existing formatting
differences across unrelated kernels. Changed device files are checked
separately. The first test compile hit the existing JSON macro's recursion
limit when adding a report field; the field now uses a separate assignment.
The failed test log is retained as `test-recursion-failure.log`; the original
full-device formatting failure was inspected but the same log path was
overwritten by the focused passing check. The status ledger retains its exit 1.

Final gates passed: host fmt, changed-device fmt, 1,829 library tests with one
pre-existing ignored test, check, warning-denying mesh-specialize/xtask Clippy,
release xtask build, pinned SM120a PTX build, and ptxas. The final PTX includes
the three headbundle2 register caps, and capped ptxas also exits zero. Candidate
recurrence uses 64 registers versus the original 56; both have zero stack,
spills, and barriers. Seven pre-existing device-source warnings remain in the
PTX compiler log. No warnings were suppressed. Bash syntax checks passed.

Local logs: `.omo/notes/gdn-gate-logs/`.

```text
afc193b16f8f2de85f6216b86f0c9281eab0afa0fc245cf367a9091b031d034d  xtask
9a9b9fd75a6171b0e888c0a75247dd6b6f48e9240934663a2b38ba904ba3a378  probes.ptx
```

`git apply --check` passed on a fresh HEAD archive and on another archive with
`vattn.patch`, `mtpfc.patch`, and `mtpdec.patch` already applied. The patch
contains only this candidate, its operator check, and its knowledge entry.
Attention, MTP FC, and draft decode files are untouched. The existing
`stream_forward.rs` remains oversized; this change adds one reporting assignment
and exposes no new separable responsibility there.

Correction to an interim progress message: the actual final library test count
is 1,829 passed, not 1,225. GPU validation remains intentionally unrun; the
ready parent script is the required next qualification, not a claimed pass.
