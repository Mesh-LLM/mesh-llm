# Boundary-check host timing instrumentation, 2026-11-05

Status: diagnostic only, default OFF. Built, tested and measured on Carrack (results below).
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

## MEASURED (Carrack RTX 5090; BF16 eager, case 10 = fresh, 8192 tokens, depth 1, 256 output tokens)
The current224 collector sets `MESH_SPECIALIZE_BOUNDARY_VERIFY_DIAGNOSTIC=on` (`.omo/notes/fork-memory-full-boundary.sh:668`).
The 406-row acceptance runner does not: it unsets every `MESH_SPECIALIZE_*` and exports only execution, max rows, KV type and
graph (`run-qualification.sh:1136-1146`), and its boundary verdict (`case_passed`) does not read the diagnostic's comparisons.

Current product xtask e637d1d8 / PTX 90182bee, idle Carrack (load ~0), one-case cases file, root
`boundary-host-timing-ab-polaris-20261106-v3`, run in order:
| Run | Diagnostic | Wall s | Result |
| --- | --- | --- | --- |
| off-warm | off | 125 | exit 0, all_passed |
| diag-on-warm | on | 290 | exit 0, all_passed |
| off-warm2 | off | 124 | exit 0, all_passed |
Speculative IDs identical in all three (sha prefix cd0e91ec). The cold first run in root `...-20261106-v2` took 302 s with the
diagnostic on and 125 s off; the warm bracket shows the ~2.3x is the diagnostic itself, not cold caches.

Per-phase split, timing build (gates-v4 xtask 0545d03d, root `boundary-host-timing-ab-polaris-20261105-v1`, Carrack load ~11-14,
so absolute times are indicative only): module JIT 12.9 s cold / 0.1 s warm, weights 9.7 s, native MTP parents 21 s, compare
4.3 s; run trial prefill 28 s of which observe persist (SHA, dedupe, write) 28 s for 2.98 GB D2H; skip trial prefill 2.7 s.
With the diagnostic on, speculative decode rose from 7.7 to 17.5 s (run) and 3.4 to 13.1 s (skip). `blocking-sync` produced
identical IDs with no material change in wall time (119 s vs 126 s under the same load).

## Conclusion
The current224 durations (BF16 ~6780 s per 56 cases) include the collector-only verify diagnostic and are not the 406-row
runner's boundary duration. On case 10 the runner's configuration takes 124-125 s against 290 s with the diagnostic. The
largest remaining per-case costs are fixed loads (~31 s weights + MTP parents) and snapshot persist on the run trial.
Per-process resource reuse is therefore not required to fit the runner's 7200 s limit.

## Full partition under the runner's environment
BF16 eager, all 56 cases, current product e637d1d8 / PTX 90182bee, the runner's boundary environment (only execution, max rows,
KV type, graph and canonical target set; no verify diagnostic), `timeout 7200`, idle Carrack, root
`boundary-runner-env-bf16-off-polaris-20261106-v1`: exit 0, all_passed, 56 cases, 2630 s, i.e. 37% of the 7200 s row timeout.
The same partition with the collector's diagnostic took ~6780 s. BF16 eager is the slowest partition measured so far.
