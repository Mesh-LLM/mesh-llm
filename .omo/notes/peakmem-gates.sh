#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu/bin:$HOME/.cargo/bin:/opt/cuda/bin:$PATH"
export RUSTUP_TOOLCHAIN=nightly-2026-09-25
export CARGO_TARGET_DIR=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/tmp/target-peakmem
cd /home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-peakmem
exec 9>/tmp/mesh-specialize-build.lock
flock 9
rustfmt --edition 2024 tools/xtask/src/specialize/parity_contract/{mod,bench,ninfer_bench,ninfer,peak_memory}.rs tools/xtask/src/specialize/parity_contract/peak_memory/tests.rs
cargo fmt --all --check 2>&1 | tee ../tmp/peakmem-logs/fmt.log
just with-lld cargo test -p xtask --bins parity_contract 2>&1 | tee ../tmp/peakmem-logs/tests.log
just with-lld cargo clippy -p xtask --all-targets -- -D warnings 2>&1 | tee ../tmp/peakmem-logs/clippy.log
