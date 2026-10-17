#!/usr/bin/env bash
set -Euo pipefail
R=$(dirname "$(realpath "$0")")
OLD=/home/ndizazzo/dev/mesh/worktrees/fp8-verify-path-repaired-20261017.PoGKql
exec > "$R/build.console.log" 2>&1
trap 'rc=$?; printf "%s\n" "$rc" > "$R/task.exit"; date -u +%FT%TZ > "$R/end-time.txt"' EXIT
export PATH="$R/tooling:/usr/local/cuda/bin:/opt/cuda/bin:/usr/local/bin:/usr/bin"
export CARGO_BUILD_JOBS=4
for name in ${!MESH_SPECIALIZE_@}; do unset "$name"; done
unset CARGO_TARGET_DIR RUSTFLAGS RUSTC RUSTC_WRAPPER
exec 9>/tmp/mesh-specialize-build.lock
flock -n 9 || exit 73
failed=0
run() {
    local name=$1
    shift
    printf 'START %s: ' "$name"; printf '%q ' "$@"; printf '\n'
    "$@" > "$R/$name.log" 2>&1
    local rc=$?
    printf '%s\n' "$rc" > "$R/$name.exit"
    printf 'END %s exit=%s\n' "$name" "$rc"
}
required() { run "$@"; [[ $(<"$R/$1.exit") == 0 ]] || failed=1; }
health() {
    systemctl --user show ninfer-qwen38.service battlecity-comfy.service -p Id -p ActiveState -p MainPID > "$R/services-$1.txt"
    curl --max-time 15 -fsS -o "$R/health-$1.body" -w '%{http_code}\n' http://127.0.0.1:1235/health > "$R/health-$1.code"
}
date -u +%FT%TZ > "$R/start-time.txt"
health before || failed=1
rustc -Vv > "$R/toolchain.txt"
cargo -V >> "$R/toolchain.txt"
rustup run nightly-2026-09-25 rustc -Vv >> "$R/toolchain.txt"
required toolchain-equivalence cmp "$R/toolchain.txt" "$OLD/toolchain.txt"
required installed-check sha256sum --check "$R/installed-before-launch.sha256"
required old-binding sha256sum --check "$R/old-evidence.sha256"
required baseline-receipt sha256sum --check "$OLD/receipt.sha256"
required baseline-hashes sha256sum --check "$OLD/hashes.txt"
required baseline-runtime-activation cmp "$R/head/crates/mesh-specialize/src/kernels/cuda/resident_native_mtp_forward/activation.rs" "$R/baseline-archive/crates/mesh-specialize/src/kernels/cuda/resident_native_mtp_forward/activation.rs"
required executable-input-equivalence cmp "$R/head-inputs.sha256" "$R/baseline-inputs.sha256"
required old-archive-equivalence diff -qr "$R/baseline-archive" "$OLD/src" --exclude=target
cd "$R/src" || exit 1
required source-check sha256sum --check "$R/candidate-files.sha256"
required host-build just specialize-tools-build
required ptx-build just specialize-ptx
if [[ $(<"$R/host-build.exit") == 0 ]]; then cp target/release/xtask "$R/bundle/xtask"; fi
if [[ $(<"$R/ptx-build.exit") == 0 ]]; then cp target/specialize/probes.ptx "$R/bundle/probes.ptx"; fi
required ptx-identical cmp "$R/bundle/probes.ptx" "$OLD/bundle/probes.ptx"
required launch-args just with-lld cargo test -p mesh-specialize --all-features --lib launch_args -- --test-threads=1
required launch-args-count rg '^test result: ok\. 6 passed; 0 failed;' "$R/launch-args.log"
for filter in completion driver_function_cache device_tokens::progress speculation::decode::suffix fp8_verify_path; do
    name="tests-${filter//::/-}"
    required "$name" just with-lld cargo test -p mesh-specialize --all-features --lib "$filter" -- --test-threads=1
    required "$name-nonzero" rg '^test result: ok\. [1-9][0-9]* passed; 0 failed;' "$R/$name.log"
done
required xtask-tests just with-lld cargo test -p xtask
required xtask-count rg '^test result: ok\. 137 passed; 0 failed;' "$R/xtask-tests.log"
required linux-check just with-lld cargo check -p mesh-specialize -p xtask --all-features --lib
run broader-validation-check just with-lld cargo check -p mesh-specialize -p xtask --all-targets --all-features
run clippy just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets --all-features -- -D warnings
rg '^error:|^ *--> ' "$R/clippy.log" > "$R/clippy-diagnostics.txt"
required clippy-baseline-equivalence diff -u "$OLD/clippy-diagnostics.txt" "$R/clippy-diagnostics.txt"
rg '^error\[|^ *--> |^error: could not compile' "$R/broader-validation-check.log" > "$R/broader-diagnostics.txt"
required broader-baseline-equivalence diff -u "$OLD/broader-diagnostics.txt" "$R/broader-diagnostics.txt"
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
required source-postcheck sha256sum --check "$R/candidate-files.sha256"
required old-binding-after sha256sum --check "$R/old-evidence.sha256"
health after || failed=1
required services-preserved cmp "$R/services-before.txt" "$R/services-after.txt"
[[ $(<"$R/health-before.code") == 200 && $(<"$R/health-after.code") == 200 ]] || failed=1
sha256sum "$R/bundle/xtask" "$R/bundle/probes.ptx" "$R/head.tar" "$R/overlay.tar" "$R/worktree.diff" "$R/head-inputs.sha256" "$R/candidate-inputs.sha256" "$R/candidate-files.sha256" "$R/build.sh" > "$R/hashes.txt"
for file in "$R"/*.exit; do printf '%s %s\n' "$(basename "$file" .exit)" "$(<"$file")"; done | jq -Rn '[inputs | split(" ") | {key: .[0], value: (.[1]|tonumber)}] | from_entries' > "$R/exitcodes.json"
rg '^test result:|^running [0-9]+ tests' "$R"/tests-*.log "$R/launch-args.log" "$R/xtask-tests.log" > "$R/test-summary.txt"
jq -n --arg root "$R" --arg baseline "$OLD" --argjson task_exit "$failed" --slurpfile exits "$R/exitcodes.json" --rawfile head "$R/head.txt" --rawfile hashes "$R/hashes.txt" --rawfile services "$R/services-after.txt" --rawfile counts "$R/test-summary.txt" '{root:$root,head:$head,task_exit:$task_exit,exits:$exits[0],hashes:$hashes,services:$services,tests:$counts,baseline_root:$baseline,baseline_decision:"reuse pinned baseline; complete source comparison differs only in documentation/evidence; executable input manifests identical",gpu_execution:"NOTRUN",gpu_devices:"PrivateDevices=yes",baseline_failures_reported_separately:true}' > "$R/result.json"
exit "$failed"
