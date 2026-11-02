#!/usr/bin/env bash
set -euo pipefail
ROOT=${1:?workspace root}
OUT="$ROOT/tmp/replay-linux-host-gates-producer-schema"
mkdir "$OUT"
exec 8>/tmp/mesh-specialize-build.lock
flock -w 86400 8
export PATH="$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu/bin:/usr/local/bin:/usr/bin:/bin"
export CARGO_TARGET_DIR="$ROOT/tmp/replay-linux-target" TMPDIR="$ROOT/tmp"
cd "$ROOT/replay-linux-source"
rustc --version > "$OUT/toolchain.log"
rustfmt --edition 2024 --check crates/mesh-specialize/src/kernels/prefill_boundary_check.rs \
    crates/mesh-specialize/src/kernels/prefill_boundary_check/replay.rs \
    tools/xtask/src/specialize/prefill_boundary_check.rs > "$OUT/fmt.log" 2>&1
printf 'REPLAY_LINUX_FMT_OK\n'
cargo check -p mesh-specialize -p xtask > "$OUT/check.log" 2>&1
printf 'REPLAY_LINUX_CHECK_OK\n'
cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings > "$OUT/clippy.log" 2>&1
printf 'REPLAY_LINUX_CLIPPY_OK\n'
cargo test -p mesh-specialize --lib kernels::prefill_boundary_check::replay::tests > "$OUT/library-tests.log" 2>&1
printf 'REPLAY_LINUX_LIBRARY_TESTS_OK\n'
cargo test -p xtask specialize::prefill_boundary_check::tests > "$OUT/cli-tests.log" 2>&1
printf 'REPLAY_LINUX_CLI_TESTS_OK\n'
just specialize-tools-build > "$OUT/build.log" 2>&1
printf 'REPLAY_LINUX_BUILD_OK\n'
