#!/usr/bin/env bash
set -euo pipefail
cd /home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-restore
export PATH="$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu/bin:$HOME/.cargo/bin:/opt/cuda/bin:$PATH"
export RUSTUP_TOOLCHAIN=nightly-2026-09-25
export CARGO_TARGET_DIR=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/tmp/target-restore
mkdir -p .omo/notes/restore-gates
exec 9>/tmp/mesh-specialize-build.lock
flock 9
cargo fmt --all --check 2>&1 | tee .omo/notes/restore-gates/fmt.log
just with-lld cargo test -p mesh-specialize --lib 2>&1 | tee .omo/notes/restore-gates/test.log
just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings 2>&1 | tee .omo/notes/restore-gates/clippy.log
