#!/usr/bin/env bash
set -Eeuo pipefail
root=$(dirname "$(realpath "$0")")
exec > "$root/build.log" 2>&1
trap 'printf "%s\n" "$?" > "$root/task.exit"' EXIT
export PATH="$root/tooling:/home/ndizazzo/.cargo/bin:/usr/local/bin:/usr/bin"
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
tests() {
    local name=$1 filter=$2 expected=$3
    run "$name" just with-lld cargo test --locked -p mesh-specialize --lib "$filter" -- --test-threads=1
    run "$name-count" rg "^test result: ok\\. $expected passed; 0 failed;" "$root/$name.log"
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
tests normalization layer00_diagnostic::normalization_values::tests 5
tests suffix layer00_diagnostic::same_fixture::suffix::tests 7
tests suffix-attachment suffix_attachment_preserves_strict_failure_and_native_admission 1
tests same-boundary layer00_diagnostic::same_fixture::boundary::tests 7
tests same-fixture layer00_diagnostic::same_fixture::tests 8
tests operands layer00_diagnostic::operands::tests 6
tests comparison layer00_comparison 5
run strict-preservation rg '^test .*diagnostic_success_and_error_preserve_failed_strict_cases \.\.\. ok$' "$root/comparison.log"
tests cuda-checker kernels::cuda::stream_forward::verify_check::tests 4
tests public-checker kernels::stream_verify_check::tests 2
run xtask-stream-verify just with-lld cargo test --locked -p xtask stream_verify -- --test-threads=1
run xtask-stream-verify-count rg '^test result: ok\. 3 passed; 0 failed;' "$root/xtask-stream-verify.log"
mapfile -t rust_paths < <(rg '\.rs$' "$root/owned-paths.txt")
run changed-rustfmt rustfmt --edition 2024 --check "${rust_paths[@]}"
run no-console-print just no-console-print
run linux-library just with-lld cargo check --locked -p mesh-specialize --all-features --lib
run all-target-check just with-lld cargo check --locked -p mesh-specialize -p xtask --all-targets --all-features
run strict-clippy just with-lld cargo clippy --locked -p mesh-specialize -p xtask --all-targets --all-features -- -D warnings
export CARGO_TARGET_DIR="$root/baseline-target"
cd "$root/baseline"
run baseline-all-target-check just with-lld cargo check --locked -p mesh-specialize -p xtask --all-targets --all-features
run baseline-strict-clippy just with-lld cargo clippy --locked -p mesh-specialize -p xtask --all-targets --all-features -- -D warnings
for kind in all-target-check strict-clippy; do
    for side in candidate baseline; do
        prefix=''
        if [[ $side == baseline ]]; then prefix=baseline-; fi
        perl -0777 -ne 'while (/^(error(?:\[[^\]]+\])?: (?!could not compile)[^\n]*\n.*?)(?=\n\n)/msg) { print "$1\n\n" }' "$root/$prefix$kind.log" > "$root/$side-$kind.diagnostics"
    done
    run "$kind-equivalence" diff -u "$root/baseline-$kind.diagnostics" "$root/candidate-$kind.diagnostics"
done
cd "$root/src"
run source-after sha256sum --quiet -c "$root/source-before.sha256"
xargs -0 sha256sum < "$root/paths.nul" > "$root/source-after.sha256"
run source-equivalence diff -u "$root/source-before.sha256" "$root/source-after.sha256"
sha256sum "$root/bundle/xtask" "$root/bundle/probes.ptx" > "$root/bundle.sha256"
tar -czf "$root/bundle.tar.gz" -C "$root/bundle" xtask probes.ptx
sha256sum "$root/bundle.tar.gz" >> "$root/bundle.sha256"
systemctl --user show ninfer-qwen38.service battlecity-comfy.service -p Id -p ActiveState -p SubState -p MainPID > "$root/services-final.txt"
run services-preserved diff -u "$root/services-before.txt" "$root/services-final.txt"
run health-final curl --max-time 10 -sS -o "$root/health-final.body" -w '%{http_code}\n' http://127.0.0.1:1235/health
for name in suffix suffix-attachment normalization same-boundary same-fixture operands comparison cuda-checker public-checker xtask-stream-verify; do
    printf '\n%s\n' "$name"
    rg '^test .* \.\.\. |^test result:' "$root/$name.log"
done > "$root/test-summaries.txt"
rg '^test .* \.\.\. ok$' "$root"/{suffix,suffix-attachment,normalization,same-boundary,same-fixture,operands,comparison,cuda-checker,public-checker,xtask-stream-verify}.log --no-filename | sort -u > "$root/unique-tests.txt"
wc -l "$root/unique-tests.txt" > "$root/unique-count.txt"
for receipt in "$root"/*.exit; do printf '%s\t%s\n' "$(basename "$receipt")" "$(cat "$receipt")"; done > "$root/exitcodes.tsv"
printf 'BUILD_ONLY_COMPLETE; STRICT FAILURES REMAIN FAILURES\n'
