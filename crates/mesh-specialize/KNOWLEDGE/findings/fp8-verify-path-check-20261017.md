# Same-input FP8 verify path diagnostic

Source base: `4257cc4e5dab42ab0c825c5a4ab34c64982db19d`, local unstaged
implementation on 2026-10-17. Repaired GPU diagnostic: five correctness shapes
PASS; diagnostic timings measured but unstable and unexplained. Sanitizers remain
NOTRUN; no controlled-clock or resource qualification. No model, inference selector, graph, device
kernel, or default changed. No new PTX inventory row is needed.

The earlier trace used different BF16/FP8 outputs and 65/67 rounds. This operator
instead supplies identical deterministic Q, E4M3FN K/V codes, and represented
FP16 scales to direct FP8 v1 and explicit-decode BF16 v2 attention. It does not
resolve the trace's missing exact status-copy callsite or qualify a fallback.

## Frozen ABI

- Timing shape: rows 5, past 32767, capacity 40960, Q heads 24, KV heads 4,
  width 256, attention scale 0.0625, split slots 85.
- `attention_split_fine_fp8`: Q/K/V/K-scale/V-scale/partial pointers, followed
  by seven u32 values rows/Q-heads/KV-heads/width/past/capacity/slots and FP32 scale.
- `attention_split_fine_bf16_v2`: Q/K-BF16/V-BF16/partial pointers, then the
  same dimensions and scale. Both partial launches use grid `[4,85,1]`, block
  `[192,1,1]`, and zero dynamic shared memory.
- `attention_split_reduce_bf16`: partial/output-BF16/raw-FP32 pointers, u32
  rows/slots. Grid `[120,1,1]`, block `[256,1,1]`. Each partial buffer is
  10,526,400 bytes before its 64-byte trailing guard.
- `kv_fp8_decode_bf16_width256`: codes/scales/output/status pointers, u32 rows.
  Grid `[131088,1,1]`, block `[256,1,1]`, once for K and once for V. Live rows
  are `(32767+5)*4`, below both device and host `MAX_LAUNCH_ROWS=262144`.
  No split decode launches are necessary for these fixed cases.

## Correctness and timing

Correctness cases use rows/past 2/15, 5/28, 2/31, 5/63, and 5/32767. The existing
independent codec and complete-dot FP64 oracle decode only the initialized prefix.
GPU decoded K/V must match CPU BF16 bits exactly, and every K/V decode-status word
must be written zero. Both attention results use the unchanged component, per-head
L2, and RNE-from-raw checks. Cross-arm bit identity is not required.

The diagnostic checks all partial records using the distinct v1 16-key and v2
32-key partitions. It checks every input and trailing guard, hashes all five input
planes, changes unused compressed capacity poison, and requires each arm's output
to remain unchanged. Unused decoded capacity starts as BF16 NaN and must remain
untouched. Completion guards drain before buffers or modules can be released;
a failed or panicking drain aborts rather than releasing potentially live owners.

Only after correctness passes, CUDA events measure four separate scopes: direct
partial plus reduce, predecoded BF16 partial plus reduce, K/V decode alone, and
K/V decode plus BF16 partial plus reduce. Decode always includes status writes.
Each scope gets five warmups and three forward/reverse blocks of 20 samples,
120 samples per scope. Reports retain explicit ordering, per-round raw arrays,
order-separated samples, and medians. Stack argument and sample arrays avoid
timing-loop allocation. Setup, allocation, uploads, oracle work, downloads, and
host status validation are outside event intervals. Final decode/status/input/
partial/output checks run after timing. Timing excludes production status-copy
overhead, encoding, model work, and full-request latency; it makes no speed claim.

## Local validation

Commands use `MACOSX_DEPLOYMENT_TARGET=26.0 just with-lld` before Cargo.

- `cargo check -p mesh-specialize -p xtask --all-features`: exit 0.
- `cargo clippy -p mesh-specialize -p xtask --all-targets --all-features -- -D warnings`:
  exit 0 after fixing new host-only test visibility and chunk iteration warnings.
- `cargo test -p mesh-specialize --all-features --lib --quiet`: exit 0, 734 tests.
- `cargo test -p xtask`: exit 0, 137 tests. An initial `--lib` attempt exited 101
  because xtask has no library target.
- `cargo build -p xtask`: exit 0. CLI manual checks reject reordered flags and an
  existing output, both exit 1; the non-Linux run exits 1 and retains the error
  report, PTX path, and SHA256. A text file served as input for this platform-error
  test only; no claim about PTX validity follows.
- Linux library cross-check exits 0 with four existing dead-code warnings.
  Cross-Clippy exits 101 with the brief's 13 baseline errors, none in owned code:
  four `kv_v_format` dead-code errors and existing lints in native Q8 projection,
  driver context/pool/cache, driver cleanup, attention preparation, embedding,
  stream FP8 status storage, and stream GDN complexity. No lint suppression added.
- The initial all-target Linux cross-check exits 101 at the existing validation
  binary's two missing `crate::kernels` imports in `driver.rs`; `--lib` checks the
  actual Linux-only diagnostic successfully.
- Changed Rust files use edition-2024 rustfmt with `skip_children=true`.
  LSP diagnostics and `just no-console-print` pass. New files stay below 250 lines.

At this original local-validation stage, no GPU commands ran. Miri cannot execute CUDA driver FFI. Source review and Linux
typechecking do not prove GPU correctness, safety, or timing. Reports survive
ordinary returned errors; process aborts, driver hangs, or external termination
can prevent report completion. The long FP64 oracle is intentionally expensive
and runs outside timing; this is a bounded diagnostic, not a fast benchmark.

## GPU diagnostic command

```sh
xtask specialize fp8-verify-path-check --ptx PATH --device 0 --output NEW_FILE
```

Use the existing unchanged PTX containing the four named entries on SM120 Linux.
The command uses strict `run_probe` argument order and create-new output semantics.
Never interpret a synthetic timing difference as production model acceleration.

## Review-blocker repair, 2026-10-17

The review of the original uncommitted diagnostic found stale successful
destinations in the alternate-poison pass and decoded-input corruption that a
later decode could overwrite. The original local/Carrack build receipts above
predate this repair and do not validate it. Later repaired GPU results are recorded below.

Destination payloads now use all-ones poison, which is NaN for both FP32 and
BF16, rather than the finite all-0xa5 payload. Payload-only rearming never writes
trailing guards. Decode rearming overwrites only the live decoded prefix and
status payloads, retaining unused decoded BF16 0x7fc1 poison and all guards.
The alternate pass saves original outputs before rearming, then checks fresh
Direct, Decode, Predecoded, and DecodeAttention executions. Decode checks exact
independent staged live bits, zero status, unused poison, and guards. Attention
checks every partial record and both output representations. Predecoded and
decode-inclusive results each retain their poison-independence comparison.

Decoded K/V checks now follow every attention execution before a later decode
or reset. This includes each warmup and each event-timed sample, with readback
after the end event has synchronized, outside the event interval. The timing
fixture also gets one separate untimed poisoned write-coverage execution per
arm. Post-timing validation checks end-state only. Individual timed samples do
not have fresh-write coverage, and the JSON explicitly reports that limitation.
Launch scopes, ABI, numeric gates, AB/BA arrays, sample counts, and medians are
unchanged. Host readbacks between samples can affect cache/thermal conditions;
these remain synthetic operator timings, not production latency measurements.

Local repair validation used serial Cargo commands, with
`MACOSX_DEPLOYMENT_TARGET=26.0 just with-lld` before Cargo:

- `cargo check -p mesh-specialize -p xtask --all-features`: exit 0.
- `cargo clippy -p mesh-specialize -p xtask --all-targets --all-features -- -D warnings`: exit 0.
- `cargo test -p mesh-specialize --all-features --lib --quiet`: exit 0, 739 tests.
- `cargo test -p xtask --quiet`: exit 0, 137 tests.
- Focused fixture tests: 9 pass, including five new behavioral checks for a
  missing live decode write, live corruption, unused-capacity corruption,
  missing status write, and nonfinite attention destination poison.
- `cargo check -p mesh-specialize --lib --all-features --target x86_64-unknown-linux-gnu`:
  exit 0 with the same four existing dead-code warnings.
- Linux library Clippy with `-D warnings`: exit 101, the same 13 documented
  baseline errors, none in owned files. No baseline suppression or repair.
- `just no-console-print`: exit 0. Its unprefixed macOS link emitted a deployment
  minimum warning from cached objects; this is separate from the warning-clean
  prefixed native Clippy run.
- Narrow edition-2024 rustfmt with `skip_children=true`; every edited Rust file
  remains below 200 total lines. No launch.rs or device code changes.
- LSP was called on every edited Rust file. Linux-only files can be unlinked on
  this macOS host. Rust-analyzer also reports false slice/array coercion and
  indexing errors in the test module; compiler, tests, and Clippy pass that code.
  LSP is not a clean validation gate here.

Host tests execute the actual poison-generation and validation functions used
by the CUDA diagnostic. Device transfer/reset wiring, actual GPU write coverage,
input immutability, sanitizer safety, and timing require a rebuilt Linux tool
and a later authorized SM120 run. No SSH, GPU, inference, service, commit, or
index operation ran for this repair.

## Repaired Carrack execution and timing follow-up

The retained [evidence package](../evidence/fp8-verify-path-check-20261017/README.md)
records five GPU correctness shapes PASS in operator-a and its profiled follow-up,
plus actual nine-fixture and 137-xtask host test logs. Build provenance binds xtask
`a56051e545b50a588b07bc6737ec22aa127e2e9de667db9f58acfca5a809d701`
and unchanged PTX `0dd8e1fd2c04372423587e20c79b2145a71c70dffe05791e5055f5f3534b828e`.
The historical validation limits above remain applicable beyond these bounded runs.

Original unprofiled event medians, direct/predecoded/decode/combined, were
3451.504/3125.552/5715.600/4720.720 us. Profiled kernel-sum medians were
2200.784/224.786/417.539/499.268 us. These are different measurements;
the original medians remain unexplained. Exact GPU event bounds are unavailable.
Nsight warned that driver 13.4 is unsupported and used 12.8 collection libraries.
Trace task exit 1 came from an offline analyzer missing-column assumption;
target, profiler and checker succeeded. Initial failures and corrected offline
analysis are retained without rerunning or rewriting originals. Independent source,
GPU correctness, and trace reviews approved the bounded diagnostic; the
[review summary](../evidence/fp8-verify-path-check-20261017/review.md) records scope
and limitations. No safety, model-gain, fallback qualification,
or general-equivalence claim follows. This collection used read-only SSH only;
it ran no Cargo, GPU workload, analyzer or service-control command.
