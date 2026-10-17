#!/usr/bin/env bash
set -Eeuo pipefail
R=$(dirname "$(realpath "$0")")
exec > "$R/build.log" 2>&1
trap 'rc=$?; printf "%s\n" "$rc" > "$R/build.exit"' EXIT
export PATH="$R/tooling:/usr/local/cuda/bin:/opt/cuda/bin:/usr/local/bin:/usr/bin"
export CARGO_TARGET_DIR="$R/target" CARGO_BUILD_JOBS=4 CUDA_VISIBLE_DEVICES=''
unset RUSTFLAGS RUSTC RUSTC_WRAPPER
for name in ${!MESH_SPECIALIZE_@}; do unset "$name"; done
exec 9>/tmp/mesh-specialize-build.lock
flock -n 9
run() {
    local name=$1 rc=0
    shift
    printf 'START %s ' "$name"; printf '%q ' "$@"; printf '\n'
    "$@" > "$R/$name.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "$R/$name.exit"
    echo "END $name rc=$rc"
    return "$rc"
}
for side in baseline candidate; do
    cd "$R/$side"
    run "$side-host" just specialize-tools-build
    cp "$R/target/release/xtask" "$R/$side-bundle/xtask"
    run "$side-ptx" just specialize-ptx
    cp "$R/target/specialize/probes.ptx" "$R/$side-bundle/probes.ptx"
    echo "0dd8e1fd2c04372423587e20c79b2145a71c70dffe05791e5055f5f3534b828e  $R/$side-bundle/probes.ptx" | sha256sum -c -
    for filter in committed_output_timing resident_model_bench::speculation speculation::accounting; do
        run "$side-test-$filter" just with-lld cargo test -p mesh-specialize --all-features --lib "$filter" -- --test-threads=1
        rg '^test result: ok\. [1-9][0-9]* passed; 0 failed;' "$R/$side-test-$filter.log"
    done
done
cd "$R/candidate"
run candidate-launch-args just with-lld cargo test -p mesh-specialize --all-features --lib launch_args -- --test-threads=1
rg '^test result: ok\. 6 passed; 0 failed;' "$R/candidate-launch-args.log"
sha256sum "$R"/*-bundle/* "$R"/*-source.tar "$R/common.patch" "$R/source-delta.json" > "$R/build-bindings.sha256"
echo BUILD_PASS
