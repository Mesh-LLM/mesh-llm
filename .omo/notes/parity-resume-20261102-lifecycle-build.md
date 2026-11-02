# Rust external lifecycle observation producer

The Linux-only xtask `specialize lifecycle-observation` now captures actual
loopback HTTP/SSE and pinned-schema request JSONL. It subscribes to the log
before requests, waits for computed prompt progress before sending a competing
request, waits for the second request's admission progress before closing the
first socket, and correlates server-generated request IDs. The output records
client observation order, not GPU execution overlap. Cancellation counts are
derived only from an actual cancelled `request_done`, never a transport error.

The report intentionally remains incomplete for engine drain, internal device
retirement and reader leases, and unexercised fairness/overload pressure. This
diagnostic is not a raw-ID C2 producer or a passing technique row. Existing
NInfer C++ APIs do not expose a C ABI; no FFI or new C++ implementation was added.

Parent reviewed the actual pinned server handlers, cancellation/error mapping,
request_done fields and schema31 against the Rust parser. The new module uses
only existing xtask dependencies and is588 lines; its tests are216 lines. Rust
LSP has no error diagnostics. Formatting and whitespace checks pass.

First serial Linux validation passed check and all five event-driven tests,
then Clippy rejected constant `chunks_exact(2)`. Parent replaced it with
`as_chunks::<2>()` without suppressing the lint. The second serial run completed
format, check, all five tests, warning-denying Clippy and tools build with0.
Tests use real sockets, channels and inotify, exact readiness/EOF events and
bounded timeouts, with no sleeps. They reject malformed/truncated framing,
admission-only progress as a computed-progress gate, duplicate terminal records,
cross-instance IDs and a false cancellation inference.

The required `just no-console-print` failed only on the same three preserved
archival `println!` calls in
`KNOWLEDGE/evidence/selected-recurrence-reference-20261017/originals/main.rs`
at78/266/284. No new observer console finding appeared. The existing mold
fallback linker warning remains. Logs are retained locally under
`/tmp/ulw-ninfer-resume-20261102.lvBlne/lifecycle-v2-logs` and in the owned remote
`lifecycle-validation-v2` root.

The separately sealed `lifecycle-bundle-v9` tools binary is
`7ad662cbb0ca391621fdecd76b81bce3c7795968233c62508d1c48075075a109`.
Its PTX remains
`11ec23f17c0ba71b1aa34a0f3e9894d02cbddec639d29bf662f18afa5d0f0d8a`.
The v7/v8 bundles are unchanged. Native server observation is not yet run;
implementation and technique qualification tasks remain open until that real
surface and remaining mechanism obligations have authentic evidence.

The parent subsequently added one end-to-end `run()` regression through the
ordered CLI parser. It drives real chunked SSE over two sockets, waits for
computed progress and second admission, observes exact first-stream EOF, writes
correlated schema31 terminal JSONL and checks all retained raw artifacts and
machine-consumed fields. The full serial Linux tooling suite then passed
237 tests,0 failed,1 existing ignored; formatting and warning-denying Clippy
passed. The preceding full-suite run passed236 before this new test. Native
server QA remains unrun; these fixtures are not a technique qualification.
