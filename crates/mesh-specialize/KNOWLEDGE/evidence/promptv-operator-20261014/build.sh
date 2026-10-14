#!/usr/bin/env bash
set -Eeuo pipefail
root=/home/ndizazzo/dev/mesh/worktrees/promptv-op-20261014.ZE3ikm
src=$root/src
export CARGO_HOME=/home/ndizazzo/dev/mesh/issue1393-q4-snapshot-20260930/target/q8-rust-cargo
export RUSTUP_HOME=/home/ndizazzo/dev/mesh/issue1393-q4-snapshot-20260930/target/q8-rustup
export CARGO_TARGET_DIR=$root/target
export CARGO_BUILD_JOBS=1
export PATH="$CARGO_HOME/bin:/opt/cuda/bin:$PATH"
export CUDA_VISIBLE_DEVICES=
unset MACOSX_DEPLOYMENT_TARGET
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
finish() {
    local rc=$?
    trap - EXIT
    printf '%s\n' "$rc" > "$root/build.rc"
    printf 'EXIT=%s\n' "$rc"
    tmux wait-for -S promptv-build-done
}
trap finish EXIT
exec 9>/tmp/mesh-specialize-build.lock
flock -x 9
mkdir -p "$root/evidence" "$root/bundle"
sha256sum "$root/source.tar.gz" > "$root/evidence/source.sha256"
rustc --version
rustup run nightly-2026-09-25 rustc --version
for step in tools ptx; do
    case "$step" in
        check) args=(with-lld cargo check -p xtask -p mesh-specialize --all-targets);;
        clippy) args=(with-lld cargo clippy -p xtask -p mesh-specialize --all-targets -- -D warnings);;
        tools) args=(specialize-tools-build);;
        ptx) args=(specialize-ptx);;
    esac
    printf 'BEGIN %s\n' "$step"
    if systemd-run --user --scope -p MemoryMax=40G timeout --foreground --kill-after=30s 7200 just --working-directory "$src" --justfile "$src/Justfile" "${args[@]}" > "$root/evidence/$step.log" 2>&1; then rc=0; else rc=$?; fi
    printf '%s\n' "$rc" > "$root/evidence/$step.rc"
    printf 'END %s exit=%s\n' "$step" "$rc"
    if ((rc != 0)); then cat "$root/evidence/$step.log"; exit "$rc"; fi
done
cp "$CARGO_TARGET_DIR/release/xtask" "$root/bundle/xtask"
cp "$src/target/specialize/probes.ptx" "$root/bundle/probes.ptx"
sha256sum "$root/bundle/xtask" "$root/bundle/probes.ptx" > "$root/bundle/hashes.txt"
printf 'BUILD_READY %s\n' "$root/bundle"
