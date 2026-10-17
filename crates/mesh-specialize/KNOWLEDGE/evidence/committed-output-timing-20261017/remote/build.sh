#!/usr/bin/env bash
set -Euo pipefail
R=$(dirname "$(realpath "$0")")
export PATH="$R/tooling:/usr/local/cuda/bin:/opt/cuda/bin:$PATH"
export CARGO_BUILD_JOBS=4
exec >"$R/build.console.log" 2>&1
trap 'rc=$?; printf "%s\n" "$rc" > "$R/build.exit"; date -u +%FT%TZ > "$R/end-time.txt"' EXIT
exec 9>/tmp/mesh-specialize-build.lock
flock 9
for name in ${!MESH_SPECIALIZE_@}; do unset "$name"; done
unset CARGO_TARGET_DIR RUSTFLAGS RUSTC RUSTC_WRAPPER
cd "$R/src" || exit 1
date -u +%FT%TZ > "$R/start-time.txt"
rustc -Vv > "$R/toolchain.txt"
cargo -V >> "$R/toolchain.txt"
rustup run nightly-2026-09-25 rustc -Vv >> "$R/toolchain.txt"
failed=0
run() {
    local name=$1
    shift
    printf 'START %s: ' "$name"
    printf '%q ' "$@"
    printf '\n'
    "$@" >"$R/$name.log" 2>&1
    local rc=$?
    printf '%s\n' "$rc" > "$R/$name.exit"
    printf 'END %s exit=%s\n' "$name" "$rc"
    if ((rc != 0)); then failed=1; fi
}
run host-build just specialize-tools-build
run ptx-build just specialize-ptx
if [[ -f target/release/xtask ]]; then cp target/release/xtask "$R/bundle/xtask"; fi
if [[ -f target/specialize/probes.ptx ]]; then cp target/specialize/probes.ptx "$R/bundle/probes.ptx"; fi
run timing-tests just with-lld cargo test -p mesh-specialize --lib committed_output_timing -- --test-threads=1
run accounting-tests just with-lld cargo test -p mesh-specialize --lib kernels::cuda::stream_forward::speculation::accounting::tests -- --test-threads=1
run report-tests just with-lld cargo test -p mesh-specialize --lib repetition_report_preserves_commit_interval_independently_of_legacy_phases -- --test-threads=1
run check just with-lld cargo check -p mesh-specialize -p xtask
run clippy just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings
run xtask-tests just with-lld cargo test -p xtask specialize::model_bench::tests -- --test-threads=1
"$R/bundle/xtask" --help > "$R/cli-help.log" 2>&1
printf '%s\n' "$?" > "$R/cli-help.exit"
"$R/bundle/xtask" specialize qwen-model-bench > "$R/cli-invalid.log" 2>&1
printf '%s\n' "$?" > "$R/cli-invalid.exit"
sha256sum "$R/bundle/xtask" "$R/bundle/probes.ptx" "$R/source.tar" > "$R/bundle/hashes.txt"
exit "$failed"
