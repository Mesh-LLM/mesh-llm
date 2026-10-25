# Technique evidence runner contract

Run `bash verify-techniques.sh ROOT`. Requires Bash, jq, shasum and standard
Unix file tools. It reads `ROOT/technique-evidence.json` and replaces only
`ROOT/technique-report.json`. Exit 0 means complete technique evidence; exit 1
means incomplete/rejected evidence, with all 15 adjudicated rows in the machine
report. Usage and unavailable tooling are operational errors, not parity passes.
Missing/malformed input still produces `complete=false`. ROOT must already exist
and be writable. Run without concurrent changes to its evidence files.

The checker does not run Cargo, a GPU, the qualification scripts, or the Rust
reducer. It consumes retained evidence. Its tests certify rejection behavior,
not runtime parity. Markdown is background only and cannot satisfy a row.

## File references and trust

A file reference is `{"path":"file-or-absolute-path","sha256":"64 lowercase hex"}`.
Every relative path resolves against ROOT, including paths nested inside live
reports, regardless of the caller's working directory. Absolute paths permit
external immutable evidence archives. Symlinks are dereferenced and the actual
file bytes are hashed; path existence alone is insufficient. No URL fetching,
environment interpolation, or command execution occurs. Newline, tab and CR in
paths are rejected. Spaces are allowed. Keep referenced files immutable during
checking. SHA256 binds bytes, not the truth or provenance of their producer.

Evidence producers and independent reviewers must establish that live reports
are actual observed comparisons, not fabricated fixture JSON. This runner is an
evidence integrity and completeness check, not a signature authority or a second
numerical/statistical implementation. A passing synthetic fixture must never be
published as qualified evidence. The current retained Markdown and partial runs
do not supply a passing bundle.

## Top-level input

The object has schema `ninfer-technique-evidence-v1`, `reference_head` equal to
`2c94555b8a74c3feff25df8a50b767c22961e559` and `model_sha256` equal to
`74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82`.
Both are also checked against the adjacent reference-contract.json.

`parity` contains file references named `report`, `manifest`, `samples`, and
`quality`. These must be the exact inputs and output of the existing certified
Rust parity gate, not an adapter's substitute report. The report schema is
`ninfer-parity-v2`, claim `final-engine-parity`, verdict `PASS`, statistics verified,
and empty incomplete/failures arrays. The required 175 unique gating metrics are
the complete 7-profile x 5-length x 5-metric cross product from the Rust model:
bf16-off/mtp1/mtp4, fp8-off/mtp1/mtp4, fastest; 106/512/2048/8192/32767;
request_wall_ns, peak_memory_bytes, target_prefill_ms, decode_tok_s,
full_request_ms. Each must pass with positive cost at most 1. Informational
metrics may coexist. The manifest must name the same pinned NInfer revision and
model on both sides, the final claim and seven pairs. This shell runner does not
rerun Rust validation of samples or quality; retain the gate execution receipt.

`rows` is exactly the literal 15 mechanism names in technique-matrix.md, once
each. Empty, duplicate, renamed, omitted or extra rows fail. Each row contains:

- `mechanism`: exact matrix label.
- `status`: only `matched` or `superior` can complete. Source-only, inferior,
  not-run and missing states remain incomplete, never waived.
- `implementation`: nonempty array of file references with an additional
  nonempty `symbol` naming the implementation/dispatch owner. Bind all relevant
  selector, dispatch, lifecycle and device sources, not merely a matching name.
- `runtime`: file reference to an independent observed comparison report.

## Independent runtime comparison

Each runtime object has schema `ninfer-technique-runtime-v1`, the same mechanism,
pin and model, `completed=true`, `exit_code=0`, and `result` equal to the row's
status. `implementation` must equal the row's complete implementation bindings.
`parity_report_sha256` equals the top-level parity report digest; `parity_inputs`
equals the entire top-level parity reference object. This prevents combining a
technique pass with another parity input/result bundle.

`oracle` is a hashed independent comparison/oracle source file. It cannot have
the same digest as any implementation source. An implementation cannot certify
itself. Review must confirm semantic independence, which a digest alone cannot.

`runs` contains exactly one `ours` and one `ninfer` observation with distinct
nonempty `process_id` strings. Both require `completed=true`, `exit_code=0`,
positive integer `dispatch_count` and `observed_cases`, and a `raw_report` file
reference to the actual retained observation bytes. These are observed counters,
not configured or expected counts. No-op dispatches cannot qualify.

`checks` contains exactly the names below for that mechanism. Every check has
`passed=true`, positive integer `ours_observations` and `ninfer_observations`,
nonnegative numeric `max_error` and predeclared `error_bound` with error within
bound, and positive numeric `cost_ratio<=1` (ours/reference cost; invert throughput
first). A superior result also needs at least one strict cost improvement.
Producers must derive these fields from the raw reports and independent oracle,
with predeclared domains/tolerances and comparison procedures retained there.
The shell does not reinterpret arbitrary raw producer formats or relax bounds.
For semantic/lifetime checks cost may be 1, but observation counts must be real.

| Mechanism | Required check names |
| --- | --- |
| Draft FC | operator, resources, throughput |
| Prompt attention | numerics, long-quality, safety, throughput |
| Quantization | operator, long-quality, throughput |
| Prefill normalization | operator, resources, throughput |
| GDN normalization/gating | default-selection, long-quality, continuation, safety |
| GDN convolution precision | operator, t2-t3-application, long-quality, safety, throughput |
| GDN recurrence/recovery | ordinary-speculative-identity, verify-fold-teacher, failure-cleanup |
| Verify projections | pinned-shapes, resources, numerics, throughput |
| Graph/device control | graph-eager, rejection, eos, interleaving, safety |
| Session initialization/reuse | fresh-poison, retained-fused, capacity, failure-cleanup, interleaving, safety |
| Scheduler/executor | lifecycle, cancellation, fairness, admission, drain |
| Context/cache ownership | memory, lifetime, replay-ownership, throughput |
| Prefix reuse | identity-bound-restore, suffix-continuation, eviction, in-flight-retirement |
| Sampling | seeded-filtering-penalties, determinism, target-distribution, speculative-acceptance |
| Benchmark semantics | raw-input-ids, call-return, capacity, matched-head, kernel-attribution |

No current qualified receipts are created by this change. Scheduler fairness and
cancellation, paged/equivalent context ownership, live prefix restoration and
distribution-correct sampling remain missing; so do the complete raw-reference
comparison, matched matrix and outstanding quality/state/safety qualifications.
