#!/usr/bin/env bash
# Isolated host-only oracle build. Does not change a frozen runtime or run CUDA.
set -euo pipefail
RT=${1:?Carrack workspace root}
TREE="$RT/qk-oracle-host-fa928176a6"
OUT=${QK_ORACLE_GATES_OUT:-$RT/tmp/qk-oracle-host-gates-fa928176a6}
TC="$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu"
export PATH="$TC/bin:/usr/local/bin:/usr/bin:/bin"
export CARGO_TARGET_DIR="$RT/tmp/qk-oracle-target-fa928176a6" TMPDIR="$RT/tmp"
mkdir "$OUT"
exec 8>/tmp/mesh-specialize-build.lock
flock -w 86400 8
cd "$TREE"
sha256sum Cargo.toml crates/mesh-specialize/src/kernels/prefill_attn_vector_io_check.rs \
    crates/mesh-specialize/src/kernels/cuda/prefill_attn_vector_io_trial.rs \
    tools/xtask/src/specialize.rs tools/xtask/src/specialize/probe.rs "$0" > "$OUT/inputs.sha256"
cargo fmt --all --check > "$OUT/fmt.log" 2>&1
printf 'QK_ORACLE_FMT_PASS\n'
cargo check -p mesh-specialize -p xtask > "$OUT/check.log" 2>&1
printf 'QK_ORACLE_CHECK_PASS\n'
cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings > "$OUT/clippy.log" 2>&1
printf 'QK_ORACLE_CLIPPY_PASS\n'
cargo test -p mesh-specialize --lib > "$OUT/tests.log" 2>&1
printf 'QK_ORACLE_LIB_TESTS_PASS\n'
cargo test -p xtask vector_io > "$OUT/cli-tests.log" 2>&1
printf 'QK_ORACLE_CLI_TESTS_PASS\n'
console_rc=0
just no-console-print > "$OUT/no-console-print.log" 2>&1 || console_rc=$?
if [[ $console_rc != 0 ]]; then
    printf 'QK_ORACLE_CONSOLE_GATE_FAILED log=%s/no-console-print.log\n' "$OUT"
fi
just specialize-tools-build > "$OUT/build.log" 2>&1
cp "$CARGO_TARGET_DIR/release/xtask" "$OUT/xtask"
sha256sum "$OUT/xtask" > "$OUT/xtask.sha256"
printf 'QK_ORACLE_HOST_BUILD_PASS executable=%s/xtask\n' "$OUT"
exit "$console_rc"
