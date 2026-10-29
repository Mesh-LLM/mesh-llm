# Phase B integration progress

Status: INCOMPLETE. Source/build checks below are not NInfer performance parity.

## Integrated and run

- The CUDA loader and offline `parity-ptx` command share one unconditional pure
  composition of the four existing launch-bound transformations. Policy defaults
  and accepted directives remain unchanged.
- Parent execution passed 21 PTX/timing tests, seven exporter tests, cross-Linux
  compilation and warning-denying Clippy for the integrated timing paths.
- Actual host CLI `xtask specialize parity-ptx --ptx target/specialize/probes.ptx
  --output NEW_DIRECTORY` exported 272 entries, raw 15,072,480 bytes and prepared
  15,072,756 bytes, with `cuda_loaded=false`. Reusing its output correctly failed
  with `File exists`, exit 1. This proves the offline CLI, not a CUDA JIT run.
- The plain opt-in `MESH_SPECIALIZE_BENCH_TIMING=raw-ids-v2` route returns typed
  output before JSON/memory reporting and records actual retained publications.
  MTP attribution now returns a typed summary instead of constructing JSON inside
  the timed decode. MTP clocks are emitted at the actual retained group boundary.
  Real GPU receipts for these new routes remain pending.

## Regression caught by the independent gate fixtures

The first registered gate test run passed 13 tests and failed four. Exact
CPython RNG/bootstrap/threshold fixtures differed by one binary64 step after
serde_json parsed their decimal values. Examples include
`0.060005638550708396` becoming `0.0600056385507084`, and
`0.9380000000000001` becoming `0.938`. The latter affected a gate threshold.

Enabling serde_json's `float_roundtrip` feature in the xtask dependency fixed
all four failures without changing the fixtures or tolerances. Parent rerun:
17 gate tests passed, 1,014 library tests passed, xtask Clippy with warnings
denied passed. The exact-statistics certification flag remains false because
Python's exact-rational standard deviation and Rust's former two-pass variance
are separately different algorithms. That unfinished proof cannot be bypassed
by a green JSON parser test.

## Still being integrated

- Actual head-boundary observers, cursor reads, terminal logits, failure cleanup
  and durable active-byte sidecars across the real fresh/reused/fused loops.
- Exact statistics reduction and independent binary64 fixtures, followed by
  current-source tests and certification before any final gate PASS.
- Source-bound real raw timing/receipt runs and the corrected matched benchmark.

The external NInfer C++ public-API measurement-wrapper question timed out without
an answer. No wrapper has been authored or built. It remains outside the Rust
engine and unapproved; independent Rust work continues. No generated-ID retokenizing
or stale README route is accepted as a substitute for raw input proof.

No default promotion occurred in Phase B. `comfyui-mcp` remains off; the service
NInfer build and excluded stream-control-comparison evidence remain untouched.
