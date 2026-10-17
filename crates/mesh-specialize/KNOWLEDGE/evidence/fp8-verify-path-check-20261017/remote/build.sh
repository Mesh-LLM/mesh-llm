#!/usr/bin/env bash
set -Euo pipefail
R=$(dirname "$(realpath "$0")")
OLD=/home/ndizazzo/dev/mesh/worktrees/fp8-verify-path-20261017.Wj0GmA
exec > "$R/build.console.log" 2>&1
trap 'rc=$?; printf "%s\n" "$rc" > "$R/task.exit"; date -u +%FT%TZ > "$R/end-time.txt"' EXIT
export PATH="$R/tooling:/usr/local/cuda/bin:/opt/cuda/bin:/usr/local/bin:/usr/bin"
export CARGO_BUILD_JOBS=4
for name in ${!MESH_SPECIALIZE_@}; do unset "$name"; done
unset CARGO_TARGET_DIR RUSTFLAGS RUSTC RUSTC_WRAPPER
exec 9>/tmp/mesh-specialize-build.lock
flock -n 9 || exit 73
cd "$R/src" || exit 1
date -u +%FT%TZ > "$R/start-time.txt"
failed=0
run() {
    local name=$1
    shift
    printf 'START %s: ' "$name"
    printf '%q ' "$@"
    printf '\n'
    "$@" > "$R/$name.log" 2>&1
    local rc=$?
    printf '%s\n' "$rc" > "$R/$name.exit"
    printf 'END %s exit=%s\n' "$name" "$rc"
}
required() {
    run "$@"
    [[ $(<"$R/$1.exit") == 0 ]] || failed=1
}
health() {
    systemctl --user show ninfer-qwen38.service battlecity-comfy.service -p Id -p ActiveState -p MainPID > "$R/services-$1.txt"
    curl --max-time 15 -fsS -o "$R/health-$1.body" -w '%{http_code}\n' http://127.0.0.1:1235/health > "$R/health-$1.code"
}
health before || failed=1
rustc -Vv > "$R/toolchain.txt"
cargo -V >> "$R/toolchain.txt"
rustup run nightly-2026-09-25 rustc -Vv >> "$R/toolchain.txt"
required installed-check sha256sum --check "$R/installed-before-launch.sha256"
required old-receipt-before sha256sum --check "$R/old-evidence.sha256"
required source-check sha256sum --check "$R/filetree.sha256"
required device-input-equivalence diff -r crates/mesh-specialize/kernels/nvptx "$OLD/src/crates/mesh-specialize/kernels/nvptx"
required launch-equivalence cmp crates/mesh-specialize/src/kernels/cuda/fp8_verify_path_check/launch.rs "$OLD/src/crates/mesh-specialize/src/kernels/cuda/fp8_verify_path_check/launch.rs"
required host-build just specialize-tools-build
required ptx-build just specialize-ptx
if [[ $(<"$R/host-build.exit") == 0 ]]; then cp target/release/xtask "$R/bundle/xtask"; fi
if [[ $(<"$R/ptx-build.exit") == 0 ]]; then cp target/specialize/probes.ptx "$R/bundle/probes.ptx"; fi
required ptx-identical cmp "$R/bundle/probes.ptx" "$OLD/bundle/probes.ptx"
required ptx-pinned bash -c '[[ $(sha256sum "$1" | cut -d " " -f1) == 0dd8e1fd2c04372423587e20c79b2145a71c70dffe05791e5055f5f3534b828e ]]' _ "$R/bundle/probes.ptx"
required fixture-tests just with-lld cargo test -p mesh-specialize --lib fp8_verify_path -- --test-threads=1
required fixture-selection rg '^test result: ok\. 9 passed; 0 failed;' "$R/fixture-tests.log"
required xtask-tests just with-lld cargo test -p xtask
required xtask-selection rg '^test result: ok\. 137 passed; 0 failed;' "$R/xtask-tests.log"
required linux-check just with-lld cargo check -p mesh-specialize -p xtask
run broader-validation-check just with-lld cargo check -p mesh-specialize -p xtask --all-targets --all-features
run clippy just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets --all-features -- -D warnings
rg '^error:|^ *--> ' "$R/clippy.log" > "$R/clippy-diagnostics.txt"
required clippy-baseline-equivalence diff -u "$OLD/clippy-diagnostics.txt" "$R/clippy-diagnostics.txt"
rg '^error\[|^ *--> |^error: could not compile' "$R/broader-validation-check.log" > "$R/broader-diagnostics.txt"
rg '^error\[|^ *--> |^error: could not compile' "$OLD/broader-validation-check.log" > "$R/prior-broader-diagnostics.txt"
required broader-baseline-equivalence diff -u "$R/prior-broader-diagnostics.txt" "$R/broader-diagnostics.txt"
run cli-help "$R/bundle/xtask" --help
required help-control cmp "$R/cli-help.log" "$OLD/cli-help.log"
run cli-reordered "$R/bundle/xtask" specialize fp8-verify-path-check --device 0 --ptx "$R/bundle/probes.ptx" --output "$R/must-not-exist.json"
printf 'existing-output-sentinel\n' > "$R/existing-output.json"
sha256sum "$R/existing-output.json" > "$R/existing-output.before.sha256"
run cli-existing "$R/bundle/xtask" specialize fp8-verify-path-check --ptx "$R/bundle/probes.ptx" --device 0 --output "$R/existing-output.json"
required cli-existing-preserved sha256sum --check "$R/existing-output.before.sha256"
run cli-invalid-device "$R/bundle/xtask" specialize fp8-verify-path-check --ptx "$R/bundle/probes.ptx" --device invalid --output "$R/invalid-device-output.json"
for case in help reordered existing invalid-device; do [[ $(<"$R/cli-$case.exit") == 1 ]] || failed=1; done
required reordered-rejection rg 'expected --ptx, --device, and --output in that order' "$R/cli-reordered.log"
required existing-rejection rg 'File exists' "$R/cli-existing.log"
required device-rejection rg 'invalid digit found in string' "$R/cli-invalid-device.log"
[[ ! -e "$R/must-not-exist.json" && ! -s "$R/invalid-device-output.json" ]] || failed=1
required source-postcheck sha256sum --check "$R/filetree.sha256"
required old-receipt-after sha256sum --check "$R/old-evidence.sha256"
health after || failed=1
required services-preserved cmp "$R/services-before.txt" "$R/services-after.txt"
[[ $(<"$R/health-before.code") == 200 && $(<"$R/health-after.code") == 200 ]] || failed=1
sha256sum "$R/bundle/xtask" "$R/bundle/probes.ptx" "$R/source.tar" "$R/worktree.diff" "$R/paths.nul" "$R/filetree.sha256" "$R/build.sh" > "$R/hashes.txt"
for file in "$R"/*.exit; do printf '%s %s\n' "$(basename "$file" .exit)" "$(<"$file")"; done | jq -Rn '[inputs | split(" ") | {key: .[0], value: (.[1]|tonumber)}] | from_entries' > "$R/exitcodes.json"
jq -n --arg root "$R" --argjson task_exit "$failed" --slurpfile exits "$R/exitcodes.json" --rawfile hashes "$R/hashes.txt" --rawfile services "$R/services-after.txt" '{root:$root,task_exit:$task_exit,exits:$exits[0],hashes:$hashes,services:$services,gpu_execution:"NOTRUN",gpu_lock_acquired:false,fixture_expected:9,xtask_expected:137,baseline_failures_reported_separately:true}' > "$R/result.json"
exit "$failed"
