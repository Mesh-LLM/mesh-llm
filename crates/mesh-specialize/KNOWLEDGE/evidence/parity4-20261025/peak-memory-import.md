# Peak memory receipt import

The parity benchmark producers now sample actual per-process device memory and
import a `peak-memory.json` sidecar before publishing receipts. The sampler runs
`nvidia-smi --query-compute-apps=pid,used_memory` against the manifest GPU UUID,
selects only the measured PID, converts MiB to bytes, and retains the maximum.
Queries are separated by 10 ms. Query execution time is additional, matching the
existing external sampler's cadence rather than claiming an exact 100 Hz rate.

Ours is measured in its benchmark process. NInfer is measured in its adapter
child, not the outer xtask process. `adapter-process.json` records that child PID
for the NInfer importer; receipt process identity remains the outer producer PID
required by the runner. The same sampling implementation serves both engines.
Sampling includes startup, warmup, and the measured request. It is a sampled
process-lifetime high-water mark, not an allocator estimate or a guarantee of
capturing allocations shorter than the sampling interval.

The sidecar binds its PID and GPU UUID and records sample count, optional peak
bytes, and any query error. Importers only set `actual-device-high-water` when
at least one matching sample exists and sampling finished without an error.
Missing sidecars and empty or failed sampling leave memory absent, so the gate
continues reporting incomplete evidence rather than accepting invented data.
Malformed sidecars and mismatched process/device identities fail import.

The standalone ours importer reads the sidecar beside its raw report. The
standalone NInfer importer reads it beside the adapter report, together with
`adapter-process.json`. Benchmark command flags and the receipt schema do not
change. Standalone benchmarks now sample too; the outer parity runner needs no
receipt rewriting or knowledge of the adapter child.

Implementation is confined to `tools/xtask/src/specialize/parity_contract/` in
the Carrack `helper-peakmem` copy of `head-equiv-integrated-20261026`. No source
changes are applied to the shared local tree. No git index operations or GPU
commands were run. Live GPU validation is intentionally left to the parent
because GPU0 is off limits.

All required gates exited 0 on Carrack under the build lock, using the requested
isolated target directory:

- `cargo fmt --all --check`
- `just with-lld cargo test -p xtask --bins parity_contract`: 58 passed,
  0 failed, 1 ignored subprocess fixture.
- `just with-lld cargo clippy -p xtask --all-targets -- -D warnings`

Logs are in `.omo/notes/peakmem-import-logs/{fmt,tests,clippy}.log`. Formatting
produces an empty log on success. Cargo emits existing workspace manifest
warnings and a linker-probe warning about mold being unavailable; the required
Clippy command still exits 0. Six new CPU-only tests cover sample parsing,
sidecar parsing, mismatched identities, empty sampling, failed sampling, and
invalid data. No live memory measurement was taken.

`.omo/notes/peakmem-import.patch` is the diff against the Carrack snapshot,
with paths for `patch -p1`. It contains only parity-contract files. Apply it at
the source tree root. The working implementation remains in the requested
Carrack `helper-peakmem` copy; local staging files are under
`.omo/notes/peakmem-work/`.
