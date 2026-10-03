#!/usr/bin/env bash
# Short sanitizer runs of the portssplit decode stack. Usage: bash san-portssplit.sh TRIAL
set -u
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003
work=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927
art=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
x=$R/target/release/xtask
ptx=$R/target/specialize/probes.ptx
trial=$R/target/specialize/$1
umask 077
mkdir "$trial" || exit 1
cd "$trial" || exit 1
sha256sum "$x" "$ptx" "$work/tokens-story-128.txt" > hashes.txt
for v in $(env | grep -o '^MESH_SPECIALIZE_[A-Z0-9_]*'); do unset "$v"; done
export MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_AB_SCHEDULE=paired-fp64 \
  MESH_SPECIALIZE_NVFP4_DECODE_SCHEDULE=prmt MESH_SPECIALIZE_STAGED_FP64_SCHEDULE=prefix-parallel-v2 \
  MESH_SPECIALIZE_FP8_DECODE_SCHEDULE=a16 MESH_SPECIALIZE_GDN_DECODE_SCHEDULE=ninfer \
  MESH_SPECIALIZE_ATTENTION_PROFILE=split-decode
env | grep '^MESH_SPECIALIZE_' | sort > env.txt
source "$work/gpu-exclusive.sh"
gpu_exclusive_begin
toks=${TOKENS:-$(cat "$work/tokens-story-128.txt")}
for tool in ${TOOLS:-memcheck synccheck racecheck}; do
  extra=()
  [ "$tool" = racecheck ] && extra=(--racecheck-num-workers 1 --racecheck-memcpy-async no)
  [ -n "${KERNELS:-}" ] && extra+=(--kernel-name "regex=$KERNELS")
  systemd-run --user --scope --quiet --unit "san-$tool-$(date +%s)" -p MemoryMax=${MEM:-32G} -p MemorySwapMax=0 \
    timeout --kill-after=30s 2400 /opt/cuda/bin/compute-sanitizer --tool "$tool" "${extra[@]}" --error-exitcode 97 \
    "$x" specialize qwen-model-bench --artifact "$art" --tokens "$toks" --output-tokens ${OUTPUTS:-3} --repetitions 1 \
    --ptx "$ptx" --device 0 --output "$trial/$tool.json" > "$tool.log" 2>&1
  echo "$tool $?" >> exits.txt
done
sha256sum "$x" "$ptx" > hashes-after.txt
date > finished.txt
