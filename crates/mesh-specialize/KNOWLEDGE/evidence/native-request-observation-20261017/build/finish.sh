#!/usr/bin/env bash
set -Eeuo pipefail
R=$(dirname "$(realpath "$0")")
exec > "$R/finish.log" 2>&1
trap 'rc=$?; printf "%s\n" "$rc" > "$R/finish.exit"' EXIT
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
cd "$R/cleanHEAD"
run cleanHEAD-broad-baseline just with-lld cargo check -p mesh-specialize --all-features --tests || [[ $(<"$R/cleanHEAD-broad-baseline.exit") == 101 ]]
run cleanHEAD-clippy-baseline just with-lld cargo clippy -p mesh-specialize --all-features --lib -- -D warnings || [[ $(<"$R/cleanHEAD-clippy-baseline.exit") == 101 ]]
for filter in resident_model_bench::speculation committed_output_timing speculation::accounting; do
    run "cleanHEAD-test-$filter" just with-lld cargo test -p mesh-specialize --all-features --lib "$filter" -- --test-threads=1
    rg '^test result: ok\. [1-9][0-9]* passed; 0 failed;' "$R/cleanHEAD-test-$filter.log"
done
cd "$R/candidate"
run candidate-xtask-clippy-corrected just with-lld cargo clippy -p xtask --all-targets --no-deps -- -D warnings || true
run candidate-help "$R/candidate-bundle/xtask" --help || [[ $(<"$R/candidate-help.exit") == 1 ]]
run control-help "$R/cleanHEAD-bundle/xtask" --help || [[ $(<"$R/control-help.exit") == 1 ]]
cd crates/mesh-specialize/KNOWLEDGE/evidence/committed-output-collector-20261017
run candidate-python-tests python3 -m unittest discover -v
run candidate-python-help python3 native_request.py --help
cd "$R"
systemctl --user show ninfer-qwen38 battlecity-comfy -p Id -p ActiveState -p SubState -p MainPID > "$R/services-after.txt"
run health-after curl -fsS --max-time 10 http://127.0.0.1:1235/health
run service-states-unchanged cmp services-before.txt services-after.txt
for side in candidate cleanHEAD; do
    python3 -c 'import hashlib,json,pathlib,sys; root=pathlib.Path(sys.argv[1]); side=sys.argv[2]; expected=json.loads((root/f"{side}-inputs.json").read_text()); errors=[name for name,value in expected.items() if not value.startswith("symlink:") and hashlib.sha256((root/side/name).read_bytes()).hexdigest()!=value]; print(side,"source binding differences:",errors); assert not errors' "$R" "$side" > "$R/$side-post-bindings.log"
done
for side in candidate cleanHEAD; do
    rg '^error|^ *-->' "$R/$side-clippy-"*.log > "$R/$side-clippy-diagnostics.txt"
done
sha256sum *-source.tar *-inputs.json source-delta.json control-correspondence.json build.sh finish.sh compare.py */xtask */probes.ptx *.exit *.log services-*.txt isolation.txt > results.sha256
printf 'FINISH_PASS_WITH_BASELINE_DIAGNOSTICS\n'
