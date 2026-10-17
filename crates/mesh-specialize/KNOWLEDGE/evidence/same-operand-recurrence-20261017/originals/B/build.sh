#!/usr/bin/env bash
set -Eeuo pipefail
root=$(dirname "$(realpath "$0")")
exec > "$root/build.log" 2>&1
trap 'printf "%s\n" "$?" > "$root/task.exit"' EXIT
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
count() {
    run "$1-count" rg "^test result: ok\\. $2 passed; 0 failed;" "$root/$1.log"
}
cd "$root/src"
run source-before sha256sum --quiet -c "$root/source-before.sha256"
run environment bash -c 'rustc -vV; cargo -V; just --version; ls -l /dev; cat /proc/self/cgroup; test ! -e /dev/nvidiactl; test -z "$CUDA_VISIBLE_DEVICES"'
test "$(cat "$root/environment.exit")" = 0
run host-build just specialize-tools-build
run ptx-build just specialize-ptx
mkdir "$root/bundle"
run bundle-copy cp target/release/xtask target/specialize/probes.ptx "$root/bundle/"
run ptx-pinned bash -c 'printf "%s  %s\n" 0dd8e1fd2c04372423587e20c79b2145a71c70dffe05791e5055f5f3534b828e "$1/bundle/probes.ptx" | sha256sum -c -' bash "$root"
run same-boundary just with-lld cargo test --locked -p mesh-specialize --lib layer00_diagnostic::same_boundary::tests -- --test-threads=1
count same-boundary 7
run same-fixture just with-lld cargo test --locked -p mesh-specialize --lib same_fixture -- --test-threads=1
count same-fixture 8
run operands just with-lld cargo test --locked -p mesh-specialize --lib layer00_diagnostic::operands::tests -- --test-threads=1
count operands 6
run comparison just with-lld cargo test --locked -p mesh-specialize --lib layer00_comparison -- --test-threads=1
count comparison 5
run strict-preservation rg '^test .*diagnostic_success_and_error_preserve_failed_strict_cases \.\.\. ok$' "$root/comparison.log"
run cuda-checker just with-lld cargo test --locked -p mesh-specialize --lib kernels::cuda::stream_forward::verify_check::tests -- --test-threads=1
count cuda-checker 4
run public-checker just with-lld cargo test --locked -p mesh-specialize --lib kernels::stream_verify_check::tests -- --test-threads=1
count public-checker 2
run xtask-stream-verify just with-lld cargo test --locked -p xtask stream_verify -- --test-threads=1
count xtask-stream-verify 3
run linux-library just with-lld cargo check --locked -p mesh-specialize --all-features --lib
run all-target-check just with-lld cargo check --locked -p mesh-specialize -p xtask --all-targets --all-features
run strict-clippy just with-lld cargo clippy --locked -p mesh-specialize -p xtask --all-targets --all-features -- -D warnings
export CARGO_TARGET_DIR="$root/baseline-target"
cd "$root/baseline"
run baseline-all-target-check just with-lld cargo check --locked -p mesh-specialize -p xtask --all-targets --all-features
run baseline-strict-clippy just with-lld cargo clippy --locked -p mesh-specialize -p xtask --all-targets --all-features -- -D warnings
cd "$root/src"
run source-after sha256sum --quiet -c "$root/source-before.sha256"
xargs -0 sha256sum < "$root/paths.nul" > "$root/source-after.sha256"
run source-manifest-equivalence diff -u "$root/source-before.sha256" "$root/source-after.sha256"
sha256sum "$root/bundle/xtask" "$root/bundle/probes.ptx" > "$root/bundle.sha256"
tar -czf "$root/bundle.tar.gz" -C "$root/bundle" xtask probes.ptx
sha256sum "$root/bundle.tar.gz" >> "$root/bundle.sha256"
systemctl --user show ninfer-qwen38.service battlecity-comfy.service -p Id -p ActiveState -p SubState -p MainPID > "$root/services-final.txt"
run health-final curl --max-time 10 -sS -o "$root/health-final.body" -w '%{http_code}\n' http://127.0.0.1:1235/health
for log in same-boundary same-fixture operands comparison cuda-checker public-checker xtask-stream-verify; do rg '^running [0-9]+ tests|^test result:' "$root/$log.log"; done > "$root/test-summaries.txt"
for receipt in "$root"/*.exit; do printf '%s\t%s\n' "$(basename "$receipt")" "$(cat "$receipt")"; done > "$root/exitcodes.tsv"
printf 'BUILD_ONLY_COMPLETE; STRICT GATES MAY BE FAILED; SEE RECEIPTS\n'
