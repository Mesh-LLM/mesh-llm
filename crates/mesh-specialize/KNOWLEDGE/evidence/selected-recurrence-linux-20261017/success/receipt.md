# Linux selected-reference retry

PASS on carrack.patio51.com, one x86_64 Linux CPU host. The actual reference
test selection executed 21 tests, all passed. The unchanged original driver
admitted all 26 retained arrays and passed all 20 exact comparisons, 6481920
words and 25657344 bytes. No mismatch or NOTRUN comparison remains.

Root: /home/ndizazzo/dev/mesh/worktrees/selected-reference-linux-retry-20261017.YaBdDp
Source commit: 44812b6570920be5d019f7457e421686bc470c81
Reference SHA256: 5d7e1a37577c86350ee623ff6c6f3c1691e040c40af4685a7a2ec6c031336ddf
Driver lock SHA256: a7c82af1224d14d921cfac909783bd635dda102c8e18ae6cfeaaa014822a8914
Fixture: 54350651 bytes, SHA256 fe173c56746b4246eaf3ce99638eb8a8b46ec3dece90393e99939006f507610e

All 55 lock packages were inspected before running Cargo. All 52 registry
archives were copied from the existing local cache with their sparse index
records and checked against the exact lockfile checksums. The previous remote
registry was copied into an owned Cargo home for workspace test dependencies.
dependency-repair-receipt.txt and locked-packages.tsv record every version and
checksum. No fetch, version downgrade, lock regeneration, or global cache edit.
Only the driver's path dependency changed, recorded in driver-path.diff.

Serial commands used just with-lld cargo test/build --offline --locked with an
owned target directory, two build jobs, and flock /tmp/mesh-specialize-build.lock.
Original parser/count/hash/nonfinite/identical/flipped-bit negative checks ran
before qualification and passed. Build, negatives, qualification and overall
process exits were all zero. The comparison plan, complete reports, and expected
manifest exactly equal the original retained run. Raw expected and observed
binaries remain under runner/.

The systemd CPU sandbox used MemoryMax=42949672960, PrivateDevices=yes and
DevicePolicy=closed. CUDA_VISIBLE_DEVICES was empty, NVIDIA_VISIBLE_DEVICES=void.
sandbox.txt captured properties from inside the live unit. The transient unit
was garbage-collected after success, so unit-after.txt shows manager defaults,
not the execution sandbox. The held SSH launch reported success, 53.205 seconds,
1.8 GiB memory peak. No GPU APIs, GPU devices, inference, or service changes.

toolchain.txt records rustc/cargo 1.99.0, LLVM23.1.1 and lld. execution.env and
cpu.txt retain the environment and CPU details. FP assumptions are correctly
rounded FP32 FMA, RNE and gradual underflow, with no fast-math/custom Rust flags.
The existing cancellation, subnormal, signed-zero and BF16 RNE tests passed.

All 25695 files in the previous failed root were hashed before and after and
matched. All 24782 exported source files match the previous committed-source
export and remain unchanged after execution. Fixture identity and user service
states match before/after, including PID/start time/restarts. Health stayed
{"status":"ok"}. Local workspace status stayed clean and original driver
source/lock hashes match. No git writes, commits, workspace edits, NInfer/model
or PTX edits occurred.

Preserved setup attempts include the initial missing local tomllib import and
an SSH quoting failure that occurred before its body executed. They were tool
setup failures, not arithmetic failures. Temporary helpers executed successfully;
basedpyright was unavailable and previously declined. No product code changed.

Original serial-M1 recovery oracle remains FAIL and original all_passed=false.
This completes only the Linux prerequisite for this layer00 two-row fixture.
It does not qualify all layers, general cross-platform arithmetic, model quality,
native recovery, native admission, or performance. kb: none, workspace edits forbidden.
