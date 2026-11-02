#!/usr/bin/env bash
set -euo pipefail
cd /home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-identity
export PATH="$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu/bin:$HOME/.cargo/bin:$PATH"
export RUSTUP_TOOLCHAIN=nightly-2026-09-25
export CARGO_TARGET_DIR=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/tmp/target-identity
mkdir -p .omo/notes/identity-gates
exec 9>/tmp/mesh-specialize-build.lock
flock 9
printf 'HOST=%s ROOT=%s TARGET=%s\n' "$(hostname)" "$PWD" "$CARGO_TARGET_DIR"
cargo fmt -p xtask
cargo fmt --all --check 2>&1 | tee .omo/notes/identity-gates/fmt.log
just with-lld cargo test -p xtask --bins parity_contract 2>&1 | tee .omo/notes/identity-gates/test.log
just with-lld cargo clippy -p xtask --all-targets -- -D warnings 2>&1 | tee .omo/notes/identity-gates/clippy.log
printf 'IDENTITY_RUST_GATES_PASS\n'
