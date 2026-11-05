# Boundary-check host timing instrumentation, 2026-11-05

Status: diagnostic only, default OFF. Built and tested; not yet run on a GPU. No timing result is recorded here yet.
Selector: `MESH_SPECIALIZE_BOUNDARY_HOST_TIMING=off|on|blocking-sync` (read once; any other value fails before CUDA work).
Code: `src/kernels/prefill_boundary_check/host_timing.rs`, `Context::with_flags` in `cuda/driver.rs`, spans in
`stream_forward/prefill_boundary_check/{mod,capture,execution}.rs`; the xtask prints one JSON line per case to stderr.

## Why
`qwen-prefill-boundary-check` takes ~6780 s for 56 BF16 cases and ~4540 s for 56 FP8 cases (current224, 2026-11-05),
against a 7200 s per-command acceptance timeout. During the run one host thread sits at ~99-100% user CPU with near-zero
system time while GPU0 is at ~10%, including 30 s windows with no file I/O and no syscalls (passive `/proc` sampling of the
live process). Source-derived estimates (`.omo/notes/boundary-host-time-attribution.md`) explain only ~2,100-3,000 s, so the
split must be measured before choosing an optimization.

## What it records
Per case: wall seconds plus thread and process user/system CPU (Linux `/proc`, null elsewhere) for context, module JIT,
weights, native parents and stream; per trial: priming, prefill, observe (count, wall, sync, D2H, persist, D2H bytes),
reference decode, speculative decode and completed; then compare and report write. Spans nest (an outer span includes its
inner spans). CPU time has 10 ms resolution. `blocking-sync` creates the context with `CU_CTX_SCHED_BLOCKING_SYNC` (0x04) to
measure how much user time is spin-waiting in synchronization; results must stay bit-identical.

## Verification
- Report bytes: unchanged with timing on or off (unit test `report_bytes_do_not_depend_on_an_active_recorder`).
- macOS: 3 host-timing tests, 33 boundary tests and 5 xtask boundary tests pass; `just no-console-print` shows only the
  three preexisting archived findings.
- Linux gates-v4 (`combined-gates-v4`, tree 19c62bbb): fmt, clippy `-D warnings`, 1978 lib tests passed / 0 failed, xtask
  boundary tests, xtask release `0545d03d`, ptxas all pass. PTX unchanged (0e7b9336): the change is host-only.

## PENDING
Two-case run (`--case-range 0..2`) with `on`, with `blocking-sync`, and with `CUDA_CACHE_DISABLE=1` on an otherwise idle
Carrack, to split per-case fixed cost (context, JIT, weights) from per-trial work and spin. That result decides between
reusing per-process resources (`.omo/notes/boundary-resource-reuse-design.md`, option A) and targeting the measured loops.
