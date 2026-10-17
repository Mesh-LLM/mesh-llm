# Native-request build-only validation

Root: `/home/ndizazzo/dev/mesh/worktrees/native-request-20261017.trou4P`
Parent: `98993c881d63709fbf1b5796edd7c01f00ffb422`

Clean HEAD and the candidate were archived locally without Git writes. The
candidate includes all tracked and non-ignored untracked files. Exact per-path
hashes are in `cleanHEAD-inputs.json` and `candidate-inputs.json`.
`source-delta.json` records exactly six changed paths, including two Rust inputs.
Post-build checks found no changes to either snapshot's archived files.

The previous control was checked against its recorded candidate-input manifest.
All recorded bindings matched. `control-correspondence.json` compares every path
with clean HEAD and lists explicit Markdown exclusions. Its conservative remaining
differences include archived evidence scripts/data and linker-probe receipts.
Rather than depend on exclusions for those files, this run built clean HEAD as
a fresh control. No production Rust/build-script mismatch was found outside
archived evidence and generated linker-probe receipts. The old control executable
was not used as the new baseline.

Both clean HEAD and candidate completed `just specialize-tools-build` and
`just specialize-ptx`, exit 0. Both PTX files have SHA-256
`0dd8e1fd2c04372423587e20c79b2145a71c70dffe05791e5055f5f3534b828e`.

Candidate xtask SHA-256:
`ac0dced59938437ed5910add8470d36141599e8f9bf78474f9f51131ece292c6`

Fresh clean-HEAD xtask SHA-256:
`78b93bb13007856bf5e749e8d976dae1faa8ee2f79ccf0236416a05ff5f44743`

| Check | Candidate exit/result | Clean HEAD exit/result |
| --- | --- | --- |
| resident_model_bench::speculation | 0, 2 passed | 0, 2 passed |
| committed_output_timing | 0, 7 passed | 0, 7 passed |
| speculation::accounting | 0, 10 passed | 0, 10 passed |
| xtask tests | 0, 137 passed | not run |
| Python collector discovery | 0, 39 passed | not run |
| all-feature library check | 0 | host build passed |
| all-feature tests check | 101, two crate::kernels import errors | same two errors |
| mesh-specialize strict library Clippy | 101, 13 errors | same error headings |
| xtask strict Clippy with dependencies | 101, dependency's 13 errors | not run |
| xtask --no-deps strict Clippy | 101, four needless-borrow errors | same four errors |
| xtask --help | 1, usage output | 1, usage output |
| native_request.py --help | 0 | not run |

The actual Linux test
`kernels::cuda::resident_model_bench::speculation::tests::repetition_report_preserves_commit_interval_independently_of_legacy_phases`
executed and passed. No zero-selected result is counted as a pass.

`build.sh` was installed completely before launch. Its exit 101 is preserved;
it stopped at dependency Clippy after all requested native builds and Rust test
suites completed. `finish.sh` exited 0 and completed the remaining checks.
`baseline-check.sh` exited 0 after recording the clean-HEAD xtask Clippy failure.
Initial and corrected diagnostic receipts are separate and unchanged.

All remote Cargo work was serial under `/tmp/mesh-specialize-build.lock` in
transient build-only units with MemoryMax=40G and PrivateDevices=yes. The first
unit's captured `isolation.txt` records 42949672960 bytes and PrivateDevices=yes.
Transient-unit properties queried after unloading revert to defaults; those
defaults do not describe the completed execution. Initial build peak was 8.2G.

No CUDA-context command, GPU execution, GPU lock, service stop/start, Git write,
commit, push, package-wide formatting, or original-evidence edit was performed.
Before and after: ninfer-qwen38 active/running, PID 194032; battlecity-comfy
inactive/dead, PID 0. HTTP 127.0.0.1:1235/health returned status ok both times.

Bounded CPU-only QA suggestion, with the build slot available:

```bash
cd /home/ndizazzo/dev/mesh/worktrees/native-request-20261017.trou4P/candidate
timeout 120s env CUDA_VISIBLE_DEVICES= CARGO_TARGET_DIR=../target \
  flock -n /tmp/mesh-specialize-build.lock \
  just with-lld cargo test -p mesh-specialize --all-features --lib \
  repetition_report_preserves_commit_interval_independently_of_legacy_phases \
  -- --test-threads=1
```

This validates report construction, not live timer values or GPU performance.
The temporary build orchestration scripts each have one responsibility and are
under 70 lines; they introduce no product APIs or variant dispatch. Python LSP
was unavailable because basedpyright installation had previously been declined.
