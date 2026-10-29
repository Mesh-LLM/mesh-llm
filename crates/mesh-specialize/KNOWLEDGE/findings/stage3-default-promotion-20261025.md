# Stage-3 default promotion (2026-10-25)

The user approved the stage-3 default-on proposal after its qualification and requested
that implementation stay in this session without subagents. This change promotes the
existing qualified kernels; it does not change their arithmetic, PTX, or launch geometry.
The qualification evidence remains in [ninfer-stage3-20261024.md](ninfer-stage3-20261024.md)
and `../evidence/stage3-20261024/packed/`.

## Defaults and opt-outs

All names below have the `MESH_SPECIALIZE_` prefix. Explicit `off` retains the previous
path. Explicit incompatible `on` requests still fail the existing admission checks.

| Setting | Unset behavior |
|---|---|
| `PREFILL_SMALL_KERNELS` | On; selects only the qualified quantize and GDN Q/K row kernels |
| `ATTN_PREP_FUSED` | On |
| `GDN_PREFILL_FUSED` | On |
| `PREFILL_RESIDUAL_NORM` | On at the compiled width |
| `FP8_GEMM_TAIL` | On for admitted final waves |
| `GDN_VERIFY_V2` | On with the default NInfer SiLU |
| `VERIFY_DOWN_ADD`, `VERIFY_FP8_SWIGLU` | On with the NInfer verify schedule, off with explicit baseline verify |
| `NVFP4_VERIFY_DOWN_V2` | Follows `VERIFY_DOWN_ADD` |
| `KV_FP8_GROUPED` | On with FP8 storage, direct split-decode attention, and no explicit direct-prompt alternative |
| `KV_FP8_VERIFY_MMA` | On with FP8 storage, direct split-decode attention, and fine verify splits |
| `KV_FP8_VERIFY_V2` | Follows grouped attention and verify MMA |
| `KV_FP8_PROMPT_MMA` | Follows grouped attention when NInfer tiled/pipelined prompt attention is enabled |
| `KV_FP8_PROMPT_MMA_V3` | Follows prompt MMA; supersedes v2 within the existing ABI |
| `MTP_DRAFT_FP8_KV` | On with FP8 target storage and split-decode attention |

KV storage itself remains BF16 by default. Selecting `KV_DTYPE=fp8` activates the
qualified FP8 paths without requiring the benchmark's long environment string. Explicit
parent opt-outs disable unset dependents instead of making ordinary BF16 startup fail.
The promotion does not change session reuse, session zeroing, speculation mode, or the
FP8 SwiGLU TMA selector.

## Verification

Existing selector tests cover unset, explicit on/off, and malformed values. Fresh-process
composed-selection tests exercise BF16, FP8, direct/grouped/prompt/verify opt-outs,
alternative attention schedules, and down-add opt-out without mutating the parent test
process's environment. GPU performance and quality evidence is the completed stage-3
qualification, not a new measurement of this default-only change.

Local checks: workspace formatting, host and Linux runtime checks, host Clippy with all
features, Linux runtime Clippy on normal targets, xtask Clippy, and all 991 library tests
passed. The Linux all-features/all-targets check also builds the separate validator,
which has a pre-existing `crate::kernels` module-resolution failure in its included
driver sources. No driver or validator source changed here. No new GPU benchmark was
run for this selector-only promotion; the completed stage-3 runs exercised these kernels
with explicit flags, and the fresh-process tests verify selection without those flags.

## Matched quick pass after promotion

A fast matched run (REPS=3, `mtp4-fp8`, pure defaults) on Carrack reproduces the qualified stack: MTP round
0.905/0.927 vs NInfer at 8K/32K, 8K full request 0.957 (PASS), 32K full 1.082, prefill 1.062/1.076. The
residual ~1-3% versus the explicit qualified column is not isolated. Three Phase-0 fastest-stack flags
stayed default-off (`MESH_SPECIALIZE_SESSION_ZERO=device`, `MESH_SPECIALIZE_MTP_SESSION_REUSE=on`,
`MESH_SPECIALIZE_FP8_SWIGLU_TMA=bulk`), but this run does not attribute the delta to them.
NInfer also used its full proposal head rather than the optimized head used by ours;
use the earlier `fastest` cells for the proposal-head-matched comparison. Evidence:
[evidence/stage3-defaults-bench-20261025/](../evidence/stage3-defaults-bench-20261025/README.md).

`just no-console-print` still fails only on the three archived `println!` calls in
`evidence/selected-recurrence-reference-20261017/originals/main.rs` (lines 78, 266, 284),
unchanged by this promotion. Rust-analyzer reports indexing errors in the existing
GDN reduction-oracle tests; Cargo compiles and runs those tests successfully.
