#!/usr/bin/env bash
set -euo pipefail
ROOT=${1:?workspace root}
TREE="$ROOT/gdn-oracle-widths-61d5e2a4f1"
OUT="$ROOT/tmp/gdn-oracle-widths-gates"
mkdir -p "$OUT"
exec 8>/tmp/mesh-specialize-build.lock
flock -w 86400 8
export PATH="$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu/bin:/usr/local/bin:/usr/bin:/bin"
export CARGO_TARGET_DIR="$ROOT/tmp/gdn-oracle-widths-target" TMPDIR="$ROOT/tmp"
cd "$TREE"
rustfmt --edition 2024 --check crates/mesh-specialize/src/kernels/cuda/verify_small_t_trial.rs > "$OUT/fmt.log" 2>&1
printf 'GDN_ORACLE_FMT_OK\n'
cargo check -p mesh-specialize > "$OUT/check.log" 2>&1
printf 'GDN_ORACLE_CHECK_OK\n'
cargo clippy -p mesh-specialize --all-targets -- -D warnings > "$OUT/clippy.log" 2>&1
printf 'GDN_ORACLE_CLIPPY_OK\n'
cargo test -p mesh-specialize --lib > "$OUT/tests.log" 2>&1
printf 'GDN_ORACLE_TESTS_OK\n'
just specialize-tools-build > "$OUT/build.log" 2>&1
printf 'GDN_ORACLE_BUILD_OK\n'
