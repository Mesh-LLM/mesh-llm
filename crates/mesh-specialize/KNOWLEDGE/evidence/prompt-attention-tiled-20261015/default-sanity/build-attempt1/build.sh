#!/usr/bin/env bash
set -Eeuo pipefail
root=/home/ndizazzo/dev/mesh/worktrees/tiled-default-20261016.ktW548
src=$root/src
export CARGO_HOME=/home/ndizazzo/dev/mesh/issue1393-q4-snapshot-20260930/target/q8-rust-cargo
export RUSTUP_HOME=/home/ndizazzo/dev/mesh/issue1393-q4-snapshot-20260930/target/q8-rustup
# Preserve other build roots. Share this fresh target between host build and tests.
export CARGO_TARGET_DIR=$root/target
export PATH="$CARGO_HOME/bin:/opt/cuda/bin:$PATH"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=
unset MACOSX_DEPLOYMENT_TARGET
mkdir -p "$root/evidence" "$root/tests"
finish() { local rc=$?; trap - EXIT; printf '%s\n' "$rc" > "$root/build.rc"; printf 'EXIT=%s\n' "$rc"; }
trap finish EXIT
exec 9>/tmp/mesh-specialize-build.lock
flock -x 9
: staged tree 434441accd36f745c514f44ebc76f1ed2b1f3eb9
rustc --version
rustup run nightly-2026-09-25 rustc --version
run_step() {
    local name=$1 rc
    shift
    printf 'BEGIN %s\n' "$name"
    if systemd-run --user --scope -p MemoryMax=40G timeout --foreground --kill-after=30s 7200 just --working-directory "$src" --justfile "$src/Justfile" "$@" > "$root/evidence/$name.log" 2>&1; then rc=0; else rc=$?; fi
    printf '%s\n' "$rc" > "$root/evidence/$name.rc"
    printf 'END %s exit=%s\n' "$name" "$rc"
    if (( rc != 0 )); then cat "$root/evidence/$name.log"; fi
    return "$rc"
}
run_step native-check with-lld cargo check -p mesh-specialize --all-targets --all-features
run_step tools-build specialize-tools-build
run_step ptx-build specialize-ptx
mkdir "$root/bundle"
cp "$CARGO_TARGET_DIR/release/xtask" "$root/bundle/xtask"
cp "$src/target/specialize/probes.ptx" "$root/bundle/probes.ptx"
sha256sum "$root/bundle/xtask" "$root/bundle/probes.ptx" > "$root/bundle/hashes.txt"
run_step prompt-attention-tests with-lld cargo test -p mesh-specialize --lib prompt_attention
cp "$root/evidence/prompt-attention-tests.log" "$root/tests/prompt_attention.log"
printf 'BUILD_READY %s\n' "$root/bundle"
