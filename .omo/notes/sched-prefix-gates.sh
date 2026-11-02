#!/usr/bin/env bash
set -euo pipefail
cd /home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-schedprefix
export PATH="$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu/bin:$HOME/.cargo/bin:/opt/cuda/bin:$PATH"
export RUSTUP_TOOLCHAIN=nightly-2026-09-25
export CARGO_TARGET_DIR=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/tmp/target-schedprefix
LOGS=$(mktemp -d "$PWD/tmp/gates-XXXXXXXX")
exec 8>/tmp/mesh-specialize-build.lock
flock 8
run() {
  local name=$1
  shift
  "$@" 2>&1 | tee "$LOGS/$name.log"
  printf 'GATE_PASS %s\n' "$name"
}
run format-apply cargo fmt --all
run format cargo fmt --all --check
run library just with-lld cargo test -p mesh-specialize --lib
run xtask-sequence just with-lld cargo test -p xtask --bins request_sequence
run xtask-runtime just with-lld cargo test -p xtask --bins technique_runtime
run clippy just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings
run xtask-build just with-lld cargo build -p xtask --bin xtask
run adapter env NINFER_ADAPTER_OUTPUT_DIR="$PWD/tmp/ninfer-adapter" bash crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/ninfer-adapter/build-adapter.sh
run syntax bash -n tmp/sched-prefix-run.sh tmp/sched-prefix-gates.sh crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/ninfer-adapter/build-adapter.sh
printf 'GATES_COMPLETE %s\n' "$LOGS"
