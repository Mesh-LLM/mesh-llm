#!/usr/bin/env bash
set -Eeuo pipefail
R=$(dirname "$(realpath "$0")")
export PATH="$R/tooling:/usr/local/cuda/bin:/opt/cuda/bin:/usr/local/bin:/usr/bin"
export CARGO_TARGET_DIR="$R/target" CARGO_BUILD_JOBS=4 CUDA_VISIBLE_DEVICES=''
unset RUSTFLAGS RUSTC RUSTC_WRAPPER
exec 9>/tmp/mesh-specialize-build.lock
flock -n 9
cd "$R/cleanHEAD"
rc=0
just with-lld cargo clippy -p xtask --all-targets --no-deps -- -D warnings > "$R/cleanHEAD-xtask-clippy-corrected.log" 2>&1 || rc=$?
printf '%s\n' "$rc" > "$R/cleanHEAD-xtask-clippy-corrected.exit"
[[ $rc == 101 ]]
{ cargo --version; rustc --version; just --version; "$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu/bin/rustc" --version; sha256sum "$R/tooling/rustup" /usr/bin/just /usr/bin/cargo /usr/bin/rustc; } > "$R/toolchain.txt"
