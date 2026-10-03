#!/usr/bin/env bash
set -euo pipefail
umask 077
export LC_ALL=C
root=/home/ndizazzo/dev/mesh/worktrees/ninfer-stem-20261002
artifact=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
fixture=/home/ndizazzo/dev/mesh/issue1393-q4-snapshot-20260930/target-batch-fixture-20260930.json
helper=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927/gpu-exclusive.sh
trial=$1
tool=$2
test ! -e "$trial"
mkdir "$trial"
cd "$trial"
for name in ${!MESH_SPECIALIZE_@}; do unset "$name"; done
export MESH_SPECIALIZE_EXECUTION=stream
export MESH_SPECIALIZE_FP8_PROFILE=exact
export MESH_SPECIALIZE_NVFP4_PROFILE=baseline
export MESH_SPECIALIZE_ATTENTION_PROFILE=exact
test "$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)" = GPU-80ded6bd-1a89-2628-3d94-902187dbab1d
sha256sum "$artifact" "$fixture" "$root/target/release/xtask" "$root/target/specialize/probes.ptx" "$helper" > hashes-before.txt
test "$(sha256sum "$artifact" | cut -d ' ' -f 1)" = 74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82
test "$(sha256sum "$fixture" | cut -d ' ' -f 1)" = c5a18c194df1cde101455a3b0167097962c8c81c76e6502593c79e4044f7806f
GIT_MASTER=1 git -C "$root" rev-parse HEAD > source-head.txt
GIT_MASTER=1 git -C "$root" diff --binary > source.patch
(cd "$root" && rg --files crates/mesh-specialize/src crates/mesh-specialize/reference tools/xtask/src/specialize | sort | xargs sha256sum) > source-files.sha256
sha256sum "$root/target/specialize/ninfer-stem-trial-20261002.sh" > trial-script.sha256
env | sort | rg '^MESH_SPECIALIZE_' > profiles.txt
rustc --version > versions.txt
just --version >> versions.txt
compute-sanitizer --version >> versions.txt
source "$helper"
gpu_exclusive_begin > exclusive-begin.log 2>&1
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory --format=csv,noheader > admission-processes.csv
if rg -q 'GPU-80ded6bd-1a89-2628-3d94-902187dbab1d' admission-processes.csv; then exit 98; fi
command=("$root/target/release/xtask" specialize native-mtp-forward-check --artifact "$artifact" --fixture "$fixture" --ptx "$root/target/specialize/probes.ptx" --device 0 --output "$trial/report.json")
case "$tool" in
  normal) ;;
  memcheck|synccheck) command=(compute-sanitizer --tool "$tool" --error-exitcode 97 "${command[@]}") ;;
  racecheck) command=(compute-sanitizer --tool racecheck --racecheck-num-workers 1 --force-synchronization-limit 1 --error-exitcode 97 "${command[@]}") ;;
  *) exit 64 ;;
esac
printf '%q ' "${command[@]}" > command.txt
printf '\n' >> command.txt
set +e
systemd-run --user --scope --quiet -p MemoryMax=32G -p MemorySwapMax=0 timeout --kill-after=30s 2400 "${command[@]}" > run.log 2>&1
result=$?
set -e
printf '%s\n' "$result" > exit-status.txt
sha256sum "$artifact" "$fixture" "$root/target/release/xtask" "$root/target/specialize/probes.ptx" "$helper" > hashes-after.txt
cmp hashes-before.txt hashes-after.txt
if test -f report.json; then jq '{all_passed,consistency_all_passed,source_arithmetic_qualified,native_mtp_admitted,model_executable,timing_claim,stem_diagnostic,error}' report.json > summary.json; fi
exit "$result"
