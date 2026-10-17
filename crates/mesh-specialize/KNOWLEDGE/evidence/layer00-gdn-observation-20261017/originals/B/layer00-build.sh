#!/usr/bin/env bash
set -Eeuo pipefail
root=$(dirname "$(realpath "$0")")
exec > "$root/build.log" 2>&1
trap 'code=$?; printf "%s\n" "$code" > "$root/task.exit"' EXIT
export PATH="$root/tooling:/home/ndizazzo/.cargo/bin:/usr/local/cuda/bin:/opt/cuda/bin:/usr/local/bin:/usr/bin"
export CARGO_BUILD_JOBS=4 CUDA_VISIBLE_DEVICES=''
unset CARGO_TARGET_DIR RUSTFLAGS RUSTC RUSTC_WRAPPER
for name in ${!MESH_SPECIALIZE_@}; do unset "$name"; done
exec 9>/tmp/mesh-specialize-build.lock
flock 9
run() {
    local name=$1 code=0
    shift
    printf 'START %s ' "$name"; printf '%q ' "$@"; printf '\n'
    printf '%q ' "$@" > "$root/$name.command"
    date --iso-8601=seconds > "$root/$name.start"
    "$@" > "$root/$name.log" 2>&1 || code=$?
    printf '%s\n' "$code" > "$root/$name.exit"
    date --iso-8601=seconds > "$root/$name.end"
    printf 'END %s rc=%s\n' "$name" "$code"
    return 0
}
cd "$root/src"
run source-before sha256sum --quiet -c "$root/source.sha256"
run environment bash -c 'rustc -vV; cargo -V; just --version; ls -l /dev; cat /proc/self/cgroup'
run host-build just specialize-tools-build
test "$(< "$root/host-build.exit")" = 0
mkdir "$root/bundle"
cp target/release/xtask "$root/bundle/xtask"
run ptx-build just specialize-ptx
test "$(< "$root/ptx-build.exit")" = 0
cp target/specialize/probes.ptx "$root/bundle/probes.ptx"
run ptx-pinned bash -c 'printf "%s  %s\n" 0dd8e1fd2c04372423587e20c79b2145a71c70dffe05791e5055f5f3534b828e "$1/bundle/probes.ptx" | sha256sum -c -' bash "$root"
test "$(< "$root/ptx-pinned.exit")" = 0
run layer00-comparison just with-lld cargo test --locked -p mesh-specialize --lib layer00_comparison -- --test-threads=1
run layer00-count rg '^test result: ok\. 5 passed; 0 failed;' "$root/layer00-comparison.log"
run existing-cuda-checker just with-lld cargo test --locked -p mesh-specialize --lib kernels::cuda::stream_forward::verify_check::tests -- --test-threads=1
run existing-public-checker just with-lld cargo test --locked -p mesh-specialize --lib kernels::stream_verify_check::tests -- --test-threads=1
run existing-package-checker just with-lld cargo test --locked -p mesh-specialize --lib packages::qwen3_8_27b::stream_verify_check -- --test-threads=1
run xtask-stream-verify just with-lld cargo test --locked -p xtask stream_verify -- --test-threads=1
run linux-runtime-check just with-lld cargo check --locked -p mesh-specialize --all-features --lib
run all-target-check just with-lld cargo check --locked -p mesh-specialize -p xtask --all-targets --all-features
run strict-clippy just with-lld cargo clippy --locked -p mesh-specialize -p xtask --all-targets --all-features -- -D warnings
export CARGO_TARGET_DIR="$root/src/target"
cd "$root/baseline"
run baseline-all-target-check just with-lld cargo check --locked -p mesh-specialize -p xtask --all-targets --all-features
run baseline-strict-clippy just with-lld cargo clippy --locked -p mesh-specialize -p xtask --all-targets --all-features -- -D warnings
cd "$root/src"
run source-after sha256sum --quiet -c "$root/source.sha256"
sha256sum "$root/bundle/xtask" "$root/bundle/probes.ptx" > "$root/bundle.sha256"
tar -czf "$root/bundle.tar.gz" -C "$root/bundle" xtask probes.ptx
sha256sum "$root/bundle.tar.gz" >> "$root/bundle.sha256"
for receipt in "$root"/*.exit; do printf '%s\t%s\n' "$(basename "$receipt")" "$(< "$receipt")"; done > "$root/exitcodes.tsv"
printf 'BUILD_AND_HOST_TESTS_COMPLETE\n'
