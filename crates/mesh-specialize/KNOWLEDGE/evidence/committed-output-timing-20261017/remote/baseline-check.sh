#!/usr/bin/env bash
set -Euo pipefail
R=$(dirname "$(realpath "$0")")
exec > "$R/baseline.console.log" 2>&1
trap 'rc=$?; printf "%s\n" "$rc" > "$R/baseline.exit"' EXIT
exec 9>/tmp/mesh-specialize-build.lock
flock 9
export CARGO_BUILD_JOBS=4
export CARGO_TARGET_DIR="$R/src/target"
for name in ${!MESH_SPECIALIZE_@}; do unset "$name"; done
cd "$R/baseline-src" || exit 1
just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings > "$R/baseline-clippy.log" 2>&1
printf '%s\n' "$?" > "$R/baseline-clippy.exit"
just with-lld cargo test -p mesh-specialize --lib kernels::cuda::stream_forward::speculation::accounting::tests -- --test-threads=1 > "$R/baseline-accounting-tests.log" 2>&1
rc=$?
printf '%s\n' "$rc" > "$R/baseline-accounting-tests.exit"
exit "$rc"
