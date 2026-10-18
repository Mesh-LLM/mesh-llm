#!/usr/bin/env bash
set -Eeuo pipefail
root=$(dirname "$(realpath "$0")")
exec > "$root/execution.log" 2>&1
finish() {
    local code=$?
    systemctl --user show ninfer-qwen38.service battlecity-comfy.service -p Id -p ActiveState -p SubState -p MainPID > "$root/services-after.txt"
    curl --max-time 10 -sS -o "$root/health-after.body" -w '%{http_code}\n' http://127.0.0.1:1235/health > "$root/health-after.code" || true
    date --iso-8601=seconds > "$root/completed.time"
    printf '%s\n' "$code" > "$root/completed.exit"
}
trap finish EXIT
export PATH="$root/tooling:/home/ndizazzo/.cargo/bin:/usr/local/bin:/usr/bin"
export CARGO_BUILD_JOBS=4 CARGO_NET_OFFLINE=true CARGO_INCREMENTAL=0
export CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=void
unset CARGO_TARGET_DIR RUSTFLAGS RUSTC RUSTC_WRAPPER
for name in ${!MESH_SPECIALIZE_@}; do unset "$name"; done
exec 9>/tmp/mesh-specialize-build.lock
flock -n 9
printf 'pid=%s lock=/tmp/mesh-specialize-build.lock\n' "$$" > "$root/build-lock.txt"
run() {
    local name=$1 code=0
    shift
    ps -eo pid,ppid,comm,args > "$root/$name.processes"
    if pgrep -x 'cargo|rustc|clippy-driver' > "$root/$name.conflicts"; then exit 75; fi
    printf '%q ' "$@" > "$root/$name.argv"
    date --iso-8601=seconds > "$root/$name.start"
    "$@" > "$root/$name.stdout" 2> "$root/$name.stderr" || code=$?
    printf '%s\n' "$code" > "$root/$name.exit"
    date --iso-8601=seconds > "$root/$name.end"
    printf '%s exit=%s\n' "$name" "$code"
}
tests() {
    local name=$1 expected=$2
    shift 2
    run "$name" just with-lld cargo test --offline --locked "$@" -- --test-threads=1
    test "$(< "$root/$name.exit")" = 0
    rg "^test result: ok\. $expected passed; 0 failed;" "$root/$name.stdout" > "$root/$name.count"
}
systemctl --user show ninfer-qwen38.service battlecity-comfy.service -p Id -p ActiveState -p SubState -p MainPID > "$root/services-before.txt"
test "$(systemctl --user is-active ninfer-qwen38.service)" = active
test "$(systemctl --user is-active battlecity-comfy.service || true)" = inactive
curl --max-time 10 -sS -o "$root/health-before.body" -w '%{http_code}\n' http://127.0.0.1:1235/health > "$root/health-before.code"
test "$(< "$root/health-before.code")" = 200
env | sort > "$root/execution.env"
{ rustc -Vv; cargo -V; just --version; "$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu/bin/rustc" -Vv; } > "$root/toolchain.txt"
{ ls -l /dev; cat /proc/self/cgroup; } > "$root/sandbox.txt"
test ! -e /dev/nvidiactl
test ! -e /dev/nvidia0
cd "$root/src"
sha256sum --quiet -c "$root/source-before.sha256"
run tools-build just specialize-tools-build
test "$(< "$root/tools-build.exit")" = 0
run ptx-build just specialize-ptx
test "$(< "$root/ptx-build.exit")" = 0
printf '%s  target/specialize/probes.ptx\n' 0dd8e1fd2c04372423587e20c79b2145a71c70dffe05791e5055f5f3534b828e | sha256sum -c - > "$root/ptx-pinned.txt"
mkdir "$root/bundle"
cp target/release/xtask target/specialize/probes.ptx "$root/bundle/"
sha256sum "$root/bundle/"* > "$root/bundle.sha256"
run registrations just with-lld cargo test --offline --locked -p mesh-specialize --all-features --lib -- --list
test "$(< "$root/registrations.exit")" = 0
tests recovery 82 -p mesh-specialize --all-features --lib recovery_
tests trial-finalization 6 -p mesh-specialize --all-features --lib trial_finalization
tests selected-reference 21 -p mesh-specialize --all-features --lib gdn_selected_recurrent_reference
tests xtask-parser 3 -p xtask --bin xtask stream_verify
tests strict-preservation 1 -p mesh-specialize --all-features --lib diagnostic_success_and_error_preserve_failed_strict_cases
run linux-library just with-lld cargo check --offline --locked -p mesh-specialize --all-features --lib
run default-tests-compile just with-lld cargo test --offline --locked -p mesh-specialize --no-run
run default-tests-check just with-lld cargo check --offline --locked -p mesh-specialize --tests
run all-target-check just with-lld cargo check --offline --locked -p mesh-specialize -p xtask --all-targets --all-features
run warning-denying-check just with-lld env RUSTFLAGS=-Dwarnings cargo check --offline --locked -p mesh-specialize -p xtask --all-targets --all-features
run strict-clippy just with-lld cargo clippy --offline --locked -p mesh-specialize -p xtask --all-targets --all-features -- -D warnings
run library-clippy just with-lld cargo clippy --offline --locked -p mesh-specialize --all-features --lib -- -D warnings
run no-console-print just no-console-print
export CARGO_TARGET_DIR="$root/baseline-target"
cd "$root/baseline"
run baseline-linux-library just with-lld cargo check --offline --locked -p mesh-specialize --all-features --lib
run baseline-default-tests-compile just with-lld cargo test --offline --locked -p mesh-specialize --no-run
run baseline-all-target-check just with-lld cargo check --offline --locked -p mesh-specialize -p xtask --all-targets --all-features
run baseline-warning-denying-check just with-lld env RUSTFLAGS=-Dwarnings cargo check --offline --locked -p mesh-specialize -p xtask --all-targets --all-features
run baseline-strict-clippy just with-lld cargo clippy --offline --locked -p mesh-specialize -p xtask --all-targets --all-features -- -D warnings
run baseline-library-clippy just with-lld cargo clippy --offline --locked -p mesh-specialize --all-features --lib -- -D warnings
for kind in all-target-check warning-denying-check strict-clippy library-clippy; do
    for side in candidate baseline; do
        prefix=''
        if [[ $side == baseline ]]; then prefix=baseline-; fi
        perl -0777 -ne 'while (/^(error(?:\[[^\]]+\])?: (?!could not compile)[^\n]*\n.*?)(?=\n\n)/msg) { print "$1\n\n" }' "$root/$prefix$kind.stderr" > "$root/$side-$kind.diagnostics"
    done
    run "$kind-equivalence" diff -u "$root/baseline-$kind.diagnostics" "$root/candidate-$kind.diagnostics"
done
cd "$root/src"
xargs -0 sha256sum < "$root/paths.nul" > "$root/source-after.sha256"
cmp "$root/source-before.sha256" "$root/source-after.sha256"
cd "$root/baseline"
sha256sum --quiet -c "$root/baseline-before.sha256"
rg '^test .* \.\.\. ok$' "$root"/{recovery,trial-finalization,selected-reference,xtask-parser,strict-preservation}.stdout --no-filename | sort -u > "$root/unique-tests.txt"
wc -l "$root/unique-tests.txt" > "$root/unique-count.txt"
tar -czf "$root/bundle.tar.gz" -C "$root/bundle" xtask probes.ptx
sha256sum "$root/bundle.tar.gz" >> "$root/bundle.sha256"
printf 'BUILD_ONLY_COMPLETE; strict failures are not green\n'
