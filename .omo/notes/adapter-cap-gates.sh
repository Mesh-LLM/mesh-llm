#!/usr/bin/env bash
# Build the explicit-capacity NInfer adapter and run the xtask Rust gates on a fresh
# archive of local HEAD plus .omo/notes/adapter-cap.patch. CPU only; no GPU use.
set -euo pipefail
R=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
SRC=$R/helper-adapter-cap-src
LOGS=$R/tmp/adapter-cap-logs
export PATH="$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu/bin:$HOME/.cargo/bin:/opt/cuda/bin:$PATH"
export RUSTUP_TOOLCHAIN=nightly-2026-09-25
export CARGO_TARGET_DIR=$R/tmp/target-adapter-cap
mkdir -p "$LOGS"
exec 9>/tmp/mesh-specialize-build.lock
flock 9
cd "$SRC"
NINFER_ADAPTER_OUTPUT_DIR=$R/helper-adapter-cap \
  bash crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/ninfer-adapter/build-adapter.sh 2>&1 | tee "$LOGS/adapter-build.log"
cargo fmt --all --check 2>&1 | tee "$LOGS/fmt.log"
just with-lld cargo test -p xtask 2>&1 | tee "$LOGS/tests.log"
just with-lld cargo clippy -p xtask --all-targets -- -D warnings 2>&1 | tee "$LOGS/clippy.log"
echo ADAPTER_CAP_GATES_OK | tee "$LOGS/done.log"
