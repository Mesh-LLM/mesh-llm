# W4 attention-input integration, 2026-10-29

## Delivered change

Patch `.omo/notes/w4attn.patch` targets HEAD
`785cdf8fb1cfb18e21a499c2d7ea6d8dae1320cf`, obtained with `git archive`.
It contains seven paths under `crates/mesh-specialize`, and applies with
`patch -p1`. A dry run against the untouched archive passed every path.
The shared source tree and Git index were not changed.

Owned Carrack tree:
`/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-w4attn`.
Owned host target: `.../tmp/target-w4attn`; PTX target:
`.../tmp/target-w4attn-ptx`. Cargo ran serially under
`flock /tmp/mesh-specialize-build.lock` through `just with-lld`.

The attention-input caller now tries the measured entry before its ordinary
Q+gate projection. `MESH_SPECIALIZE_FP8_ATTN_W4=on|off` defaults off and rejects
unknown values during runtime construction. Selection requires noncanonical
execution, the ninfer verify schedule, FP8 weights, five rows, K5120,
N>=10240, N%16==0, and existing operand alignment admission. Smaller attention
K/V projections keep W16. GDN, head, and MLP never call this override.
`execution.stream_forward` reports `verify_schedule.attention_w4`, including
the requested arm, resolved entry, geometry, and successful host enqueues.
Enqueue counts include graph capture and exclude graph replays.

Only `fp8_gap_attn_t5_w4s1` was ported from `kernel-gap.patch`. The measured
entry uses capacity8, 128 threads and 8192 static shared bytes. The supplied
capacity16 description refers to NInfer's segmented implementation, not this
measured candidate. Changing capacity would invalidate the supplied timing
comparison, so the measured device code was preserved verbatim. Its arithmetic
is CHANGED, not a bit-identity claim. The operator-check command was not needed
for this integration and was not ported.

The knowledge finding contains the supplied six-width timing table and links
the independent operator evidence. The assembly inventory identifies the new
entry and reused PTX operations.

## Parent request run

Run `bash .omo/notes/w4attn-ab.sh` on Carrack after placing the deliverable
script there. It acquires the GPU0 lock before any GPU action and creates a
unique `/data/parity4-evidence-20261025/w4attn-request-ab-20261029-*` directory.
It uses the owned built xtask/PTX by default, or `W4ATTN_BUNDLE` if set.
The protocol mirrors `RT/inputs/shared-fp8-ab.sh`: seven alternating off/on
pairs for each of BF16 and FP8 KV, fresh processes, MTP4, pg19-8k, 256 outputs,
capacity40960, graphs auto, raw-ids-v2 timing, and canonical target off.
Other experimental environment overrides are cleared before both arms.
Raw JSON, process logs, IDs, selector receipts, phase verify milliseconds per
round, total decode milliseconds per round, and pair ID comparisons are kept.
ID differences are recorded rather than silently assumed equivalent.

## Gate evidence

Local logs: `.omo/notes/w4attn-logs/`. Remote logs and executable/PTX bundle:
`helper-w4attn/.omo/w4attn-build/`.
Pinned Rust toolchain: nightly-2026-09-25-x86_64-unknown-linux-gnu.

- `cargo fmt --all --check`: PASS after applying formatting in the owned copy.
- `just with-lld cargo test -p mesh-specialize --lib`: PASS, 1828 passed,
  zero failed, one existing ignored test.
- `just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings`:
  PASS.
- `just with-lld cargo build --release -p xtask`: PASS.
- PTX build for `sm_120a` with `-Zbuild-std=core`: PASS. Seven existing
  warnings in unrelated device sources remain in `ptx.log`.
- `ptxas -arch=sm_120a -v --entry fp8_gap_attn_t5_w4s1`: PASS, 56 registers,
  8192 static shared bytes, one barrier, zero stack and zero spill bytes.
- Prepared PTX includes headbundle2.sh's existing 168/80-register caps on
  unrelated prefill/shared-token entries. The W4 resource check passed again
  after this preparation. Final bundle hashes are in `w4attn-logs/SHA256SUMS`.
- Shell `bash -n` for both delivered scripts: PASS.
- Rust LSP diagnostics on the new runtime selector: no errors.

The first test compile caught private sibling-module visibility, fixed before
the successful run. `test-first.log` retains that failure. Existing Cargo
manifest and linker notices remain in the logs, without suppression.
GPU inference, quality, and request timing are intentionally not run by this
helper. GPU0 and its lock were untouched. Bash LSP is unavailable; shell syntax
was checked directly.
