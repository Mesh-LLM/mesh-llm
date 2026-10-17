#!/usr/bin/env bash
set -Eeuo pipefail
R=$(dirname "$(realpath "$0")")
exec > "$R/build.log" 2>&1
trap 'rc=$?; printf "%s\n" "$rc" > "$R/build.exit"' EXIT
export PATH="$R/tooling:/usr/local/cuda/bin:/opt/cuda/bin:/usr/local/bin:/usr/bin"
export CARGO_TARGET_DIR="$R/target" CARGO_BUILD_JOBS=4 CUDA_VISIBLE_DEVICES=''
export PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX="$R/pycache"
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
    printf 'END %s rc=%s\n' "$name" "$rc"
    return "$rc"
}
nonzero_tests() {
    rg '^test result: ok\. [1-9][0-9]* passed; 0 failed;' "$R/$1.log"
}
systemctl --user show ninfer-qwen38 battlecity-comfy -p Id -p ActiveState -p SubState -p MainPID > "$R/services-before.txt"
run health-before curl -fsS --max-time 10 http://127.0.0.1:1235/health
systemctl --user show "$(basename "$R")" -p MemoryMax -p PrivateDevices > "$R/isolation.txt"
if [[ $(<"$R/build-cleanHEAD") == yes ]]; then
    cd "$R/cleanHEAD"
    run cleanHEAD-host just specialize-tools-build
    cp "$R/target/release/xtask" "$R/cleanHEAD-bundle/xtask"
    run cleanHEAD-ptx just specialize-ptx
    cp target/specialize/probes.ptx "$R/cleanHEAD-bundle/probes.ptx"
else
    cp /home/ndizazzo/dev/mesh/worktrees/mtp-stack-mode-20261017.erALDt/candidate-bundle/{xtask,probes.ptx} "$R/cleanHEAD-bundle/"
fi
cd "$R/candidate"
run candidate-host just specialize-tools-build
cp "$R/target/release/xtask" "$R/candidate-bundle/xtask"
run candidate-ptx just specialize-ptx
cp target/specialize/probes.ptx "$R/candidate-bundle/probes.ptx"
printf '0dd8e1fd2c04372423587e20c79b2145a71c70dffe05791e5055f5f3534b828e  %s\n' "$R/candidate-bundle/probes.ptx" | sha256sum -c -
for filter in resident_model_bench::speculation committed_output_timing speculation::accounting; do
    run "candidate-test-$filter" just with-lld cargo test -p mesh-specialize --all-features --lib "$filter" -- --test-threads=1
    nonzero_tests "candidate-test-$filter"
done
run candidate-xtask-tests just with-lld cargo test -p xtask -- --test-threads=1
nonzero_tests candidate-xtask-tests
run candidate-broad-initial just with-lld cargo check -p mesh-specialize --all-features --tests || true
run candidate-clippy-initial just with-lld cargo clippy -p mesh-specialize --all-features --lib -- -D warnings || true
run candidate-lib-corrected just with-lld cargo check -p mesh-specialize --all-features --lib
run candidate-xtask-clippy just with-lld cargo clippy -p xtask --all-targets -- -D warnings
run candidate-help "$R/candidate-bundle/xtask" --help || [[ $(<"$R/candidate-help.exit") == 1 ]]
run control-help "$R/cleanHEAD-bundle/xtask" --help || [[ $(<"$R/control-help.exit") == 1 ]]
cd crates/mesh-specialize/KNOWLEDGE/evidence/committed-output-collector-20261017
run candidate-python-tests python3 -m unittest discover -v
run candidate-python-help python3 native_request.py --help
cd "$R"
systemctl --user show ninfer-qwen38 battlecity-comfy -p Id -p ActiveState -p SubState -p MainPID > "$R/services-after.txt"
run health-after curl -fsS --max-time 10 http://127.0.0.1:1235/health
run service-states-unchanged cmp services-before.txt services-after.txt
sha256sum *-source.tar *-inputs.json source-delta.json control-correspondence.json build.sh compare.py */xtask */probes.ptx > results.sha256
printf 'BUILD_TEST_PASS\n'
