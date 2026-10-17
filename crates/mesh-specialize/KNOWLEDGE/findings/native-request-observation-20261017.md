# Native-request observation, 2026-10-17

Status: independently reviewed additive diagnostic, exercised on Linux and in
12 measured live calls, based on parent HEAD `98993c881`. Review `bg_a4987ca1`
approved the bounded diagnostic with no blockers. Both live tasks remain failed;
successful offline verification does not rewrite their exits. No cross-engine
qualification, speedup, allocation-cost, or gain claim follows. The original
macOS host-only checkpoint below is historical, not the current QA status.

## Endpoints and preservation

Plain `resident_model_bench.rs::run_repetition` starts one `Instant` immediately
before `Session::new`. It remains continuous through session allocation, existing
prefill/decode waits, all intermediate memory samples, graph destruction, cursor
checks, and legacy report construction. Immediately after the existing
`drop(session)` and `context.synchronize()`, it freezes elapsed seconds, then
adds `native_request_wall_seconds` to the report before the final release memory
sample. No existing timer, checkpoint, formula, wait, default, or kernel moved.

MTP `resident_model_bench/speculation.rs::repetition_report` exports the exact
existing outer `sequence_wall_seconds` value as `native_request_wall_seconds`.
There is no new MTP clock or decode change. The existing report fixture separates
outer wall 11 seconds, prefill/draft/decode phases 2/3/4 seconds, and independent
commit wall 30 ms. Its added assertions retain all those distinctions.

The companion `native_request.py` reuses `boundary.Source/Expectation`,
`ours.collect`, `ninfer.collect`, and `ninfer.events`. It cannot admit a source
rejected by the accepted-output collector. It requires the exact new local
scalar, with no synonym or legacy fallback. NInfer requires matched
`request_done.timings_seconds.total - prepare`, strictly finite nonnegative
inputs and total greater than prepare. It emits seconds, not a rate. A request
rate would use actual N/seconds, never the accepted-output N-1 formula.

Schema `native-request-observation-v1` includes the source-specific boundary,
mode/KV/capacity, prompt/requested/actual output counts, supplied binding, and
hashes of all input bytes including expectation. `cross_engine_qualified=false`.
The seven existing Python modules/tests retain their pre-edit SHA-256 bytes.
Only their README has an appended companion section. Historical collector,
report gates, thresholds, and archived observations are unchanged.

## Pinned source references and limits

References come from [the reviewed boundary investigation](ninfer-timing-boundaries-20261017.md),
NInfer `d44ab58408aa389728cd8b1ee50179527e1f3e0d`:

- `engine_core.h:874-880`: total uses prepare plus submission-to-now, before
  final sequence/lane/budget resets. `840-842,957-964` put planning/prompt release
  and resource finishing before that timestamp.
- `generation_service.cpp:427-438`: service prepare replaces engine prepare
  in exported total. Subtracting exported prepare leaves the engine-submitted
  interval, not HTTP delivery.
- `request_log.cpp:573-576`: exact `timings_seconds` prepare/total export.
- `program_impl.cpp:38-89` and `apps/serve/main.cpp:63-90`: persistent arena,
  program, and runtime preparation at startup, plus mandatory server warmup.
- Local contrast `resident_model_bench.rs:438-533` and
  `resident_model_bench/speculation.rs:112-114` identifies the selected clocks;
  `stream_forward/speculation/bench.rs:58-98` includes allocation and cleanup
  inside the existing outer MTP decode call.

Plain local timing includes session creation/release, drain, intermediate memory
sampling, and legacy report construction. MTP includes allocation and cleanup.
NInfer excludes final sequence/lane/budget reset and startup persistent
arena/program/runtime preparation. Mandatory hi4 server warmup versus local
warmup remains unequal. Existing supplied source/log bindings do not prove server
token IDs or binary-source correspondence. Predicate labels establish no
equivalence. This is NOT aligned TTFT/HTTP latency, identical GPU completion/work
policy, isolated allocation cost, or end-to-end qualification.

## Original host validation checkpoint

All Cargo commands ran serially in the exclusively assigned slot, prefixed with
`MACOSX_DEPLOYMENT_TARGET=26.0 just with-lld`:

| Command after prefix | Exit and observation |
| --- | --- |
| `rustfmt --edition 2024 --config skip_children=true` on the two owned Rust files | 0, no broad formatting |
| `cargo check -p mesh-specialize -p xtask --all-features` | 0 |
| `cargo clippy -p mesh-specialize -p xtask --all-targets --all-features -- -D warnings` | 0 |
| `cargo check -p mesh-specialize --all-features --lib --target x86_64-unknown-linux-gnu` | 0, four known kv_v_format warnings |
| `cargo check -p mesh-specialize --tests --target x86_64-unknown-linux-gnu` | 0, Linux report fixture typechecked; one known kv_v_format warning |
| `cargo test -p mesh-specialize --all-features --lib resident_model_bench` | 0, zero tests selected on macOS; NOT report-fixture execution |
| `cargo check -p mesh-specialize --all-features --tests --target x86_64-unknown-linux-gnu` | 101, known validation binary imports `crate::kernels` missing in driver.rs:22-23 |
| `cargo clippy -p mesh-specialize --all-features --lib --target x86_64-unknown-linux-gnu -- -D warnings` | 101, known 13 baseline errors, none in owned files |
| `just no-console-print` | 0 |

Python used `/opt/homebrew/bin/python3`. Pre-edit unittest discovery passed
31 tests, exit 0. Final discovery with `PYTHONDONTWRITEBYTECODE=1` passed 39,
exit 0. Added scenarios cover plain/MTP1/MTP4 actual-shaped receipts, native 11
versus phases and commit wall, total-minus-prepare, missing/bool/nonfinite/
nonpositive local scalar, missing/invalid/reversed NInfer timing inputs, wrong
event/request binding, unchanged legacy observations except changed source
hashes, and both real CLI branches with source-hash checks. The CLI failure path
rejects a missing scalar with exit 1 and no stdout. `--help` exited 0.
Explicit `python3 -m py_compile` on both new files exited 0, directing bytecode
outside the checkout. Rust LSP reports no diagnostics; Python LSP is unavailable
because basedpyright installation was previously declined.

At that original checkpoint, Linux report-fixture execution, GPU/CUDA execution,
live timer values, new archive replay, and independent review were NOT RUN.
The later evidence below supersedes those pending statuses only within its
bounded diagnostic scope. Sanitizers, instrumentation-overhead measurement, and
every cross-engine qualification scenario remain unqualified.

## Completed diagnostic QA

The [sealed evidence](../evidence/native-request-observation-20261017/README.md)
retains Linux build/test receipts, live failures, archive replay, source bindings,
and independent approval. Actual Linux tests passed with exit 0: two report
tests, seven clock tests, ten accounting tests, and 137 xtask tests. Collector
discovery passed all 39 Python tests with exit 0. These are executed tests, not
the original macOS zero-selected result.

Strict Linux checks are not blanket green. Fresh clean-HEAD comparison retained
the same 13 mesh-specialize Clippy errors, four xtask Clippy errors, and two
validation-binary import errors. Their checks exited 101. The build wrapper's
exit 101 remains recorded separately from successful builds and focused tests.

Archive replay admitted 245 NInfer native observations and rejected 52 older
local reports missing the new field. It did not invent a fallback clock. Parent
checks verified 1,241 live seal bindings, 932 archive seal bindings, 3,391 original
archive inputs, 12 measured calls, and 24 collector CLI results.

The 12 measured live calls comprise two control/candidate identity pairs and
eight diagnostic cross-engine samples. Ten native observations were admitted;
the two old controls lacked the native field. Both actual live tasks exited 1
after checker/bookkeeping failures and remain failed. The initial offline
finalizer also failed. Corrected `offline-final-v2` verification exited 0, but
that is offline verification, not a successful live task. Failed receipts and
copied original bytes remain unchanged.

This closes only the native-observation diagnostic gate. Cleanup, GPU readiness,
warmup, token-ID, and source/binary asymmetries remain as described above.
`cross_engine_qualified=false`; aligned TTFT, full benchmark qualification,
items 25 and 26 qualification, and performance gains are not established.

Design review: the new companion owns only native-request observation extraction,
uses existing typed admission boundaries and errors, introduces no dependency or
timing framework, and emits no derived request rate. New Python files stay below
200 pure lines. The existing larger Rust bench remains intact because this
bounded change explicitly forbids helper abstractions or unrelated refactoring.
