#!/usr/bin/env bash
# memcheck, racecheck and synccheck on the NInfer chunked GDN prefill kernels (default schedule),
# story-128 prompt (106 rows >= 16, so the two-launch NInfer path runs in every GDN layer).
set -u
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003
work=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927
trial=$R/target/specialize/$1
umask 077
mkdir "$trial" || exit 2
cd "$trial" || exit 2
xtask=$R/target/release/xtask
ptx=$R/target/specialize/probes.ptx
sha256sum "$xtask" "$ptx" "$work/tokens-story-128.txt" > hashes.txt
for v in $(env | grep -o '^MESH_SPECIALIZE_[A-Z0-9_]*'); do unset "$v"; done
export MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_SPECULATION=mtp4 MESH_SPECIALIZE_DECODE_GRAPH=off MESH_SPECIALIZE_VERIFY_GRAPH=off MESH_SPECIALIZE_GDN_GATING_SCHEDULE=ninfer MESH_SPECIALIZE_VERIFY_ATTENTION_SCHEDULE=fine
source "$work/gpu-exclusive.sh"
gpu_exclusive_begin
toks=$(cat "$work/tokens-story-128.txt")
for tool in ${TOOLS:-memcheck racecheck synccheck}; do
  extra=()
  [ "$tool" = racecheck ] && extra=(--racecheck-num-workers 1 --racecheck-memcpy-async no --launch-count 4)
  systemd-run --user --scope --quiet --unit "san-gdnn-$tool-$(date +%s)" -p MemoryMax=48G -p MemorySwapMax=0 \
    timeout --kill-after=30s 5400 /opt/cuda/bin/compute-sanitizer --tool "$tool" --error-exitcode 97 \
    --kernel-name "regex=${REGEX:-fp8_a8_swiglu_prefill}" "${extra[@]}" \
    "$xtask" specialize qwen-model-bench --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
    --tokens "$toks" --output-tokens 12 --repetitions 1 \
    --ptx "$ptx" --device 0 --output "$trial/$tool.json" > "$tool.log" 2>&1
  echo "$tool $?" >> exits.txt
done
sha256sum "$xtask" "$ptx" > hashes-after.txt
date -Is > finished.txt
