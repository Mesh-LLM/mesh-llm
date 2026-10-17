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
    printf 'START %s\n' "$name"
    printf '%q ' "$@" > "$root/$name.command"
    date --iso-8601=seconds > "$root/$name.start"
    "$@" > "$root/$name.log" 2>&1 || code=$?
    printf '%s\n' "$code" > "$root/$name.exit"
    date --iso-8601=seconds > "$root/$name.end"
    printf 'END %s rc=%s\n' "$name" "$code"
}
required() { test "$(< "$root/$1.exit")" = 0; }
count() {
    run "$1-count" rg "^test result: ok\\. $2 passed; 0 failed;" "$root/$1.log"
    required "$1-count"
}
cd "$root/src"
run source-before sha256sum --quiet -c "$root/source.sha256"
required source-before
run environment bash -c 'rustc -vV; cargo -V; just --version; ls -l /dev; cat /proc/self/cgroup; test ! -e /dev/nvidiactl; test -z "$CUDA_VISIBLE_DEVICES"'
required environment
run host-build just specialize-tools-build
required host-build
mkdir "$root/bundle"
cp target/release/xtask "$root/bundle/xtask"
run ptx-build just specialize-ptx
required ptx-build
cp target/specialize/probes.ptx "$root/bundle/probes.ptx"
run ptx-pinned bash -c 'printf "%s  %s\n" 0dd8e1fd2c04372423587e20c79b2145a71c70dffe05791e5055f5f3534b828e "$1/bundle/probes.ptx" | sha256sum -c -' bash "$root"
required ptx-pinned
run same-fixture just with-lld cargo test --locked -p mesh-specialize --lib same_fixture -- --test-threads=1
required same-fixture
count same-fixture 8
run operands just with-lld cargo test --locked -p mesh-specialize --lib layer00_diagnostic::operands::tests -- --test-threads=1
required operands
count operands 6
run comparison just with-lld cargo test --locked -p mesh-specialize --lib layer00_comparison -- --test-threads=1
required comparison
count comparison 5
run strict-preservation rg '^test .*diagnostic_success_and_error_preserve_failed_strict_cases \.\.\. ok$' "$root/comparison.log"
required strict-preservation
run cuda-checker just with-lld cargo test --locked -p mesh-specialize --lib kernels::cuda::stream_forward::verify_check::tests -- --test-threads=1
required cuda-checker
count cuda-checker 4
run public-checker just with-lld cargo test --locked -p mesh-specialize --lib kernels::stream_verify_check::tests -- --test-threads=1
required public-checker
count public-checker 2
run xtask-stream-verify just with-lld cargo test --locked -p xtask stream_verify -- --test-threads=1
required xtask-stream-verify
count xtask-stream-verify 3
run linux-library just with-lld cargo check --locked -p mesh-specialize --all-features --lib
required linux-library
run all-target-check just with-lld cargo check --locked -p mesh-specialize -p xtask --all-targets --all-features
run strict-clippy just with-lld cargo clippy --locked -p mesh-specialize -p xtask --all-targets --all-features -- -D warnings
export CARGO_TARGET_DIR="$root/baseline-target"
cd "$root/baseline"
run baseline-all-target-check just with-lld cargo check --locked -p mesh-specialize -p xtask --all-targets --all-features
run baseline-strict-clippy just with-lld cargo clippy --locked -p mesh-specialize -p xtask --all-targets --all-features -- -D warnings
cd "$root/src"
run source-after sha256sum --quiet -c "$root/source.sha256"
required source-after
sha256sum "$root/bundle/xtask" "$root/bundle/probes.ptx" > "$root/bundle.sha256"
tar -czf "$root/bundle.tar.gz" -C "$root/bundle" xtask probes.ptx
sha256sum "$root/bundle.tar.gz" >> "$root/bundle.sha256"
printf 'BUILD_ONLY_COMPLETE; BASELINE FAILURES ARE NOT PASSES\n'
