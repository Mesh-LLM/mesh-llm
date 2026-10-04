#!/usr/bin/env bash
# Per-kernel sanitizer runs for the portssplit kernels on small synthetic inputs.
set -u
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003
work=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927
trial=$R/target/specialize/$1
umask 077
mkdir "$trial" || exit 2
cd "$trial" || exit 2
xtask=$R/target/release/xtask
ptx=$R/target/specialize/probes.ptx
sha256sum "$xtask" "$ptx" > hashes.txt
for v in $(env | grep -o '^MESH_SPECIALIZE_[A-Z0-9_]*'); do unset "$v"; done
source "$work/gpu-exclusive.sh"
gpu_exclusive_begin
# name|command|kernel regex
checks=(
  "prompt|attention-prompt-check|attention_prompt"
)
for entry in "${checks[@]}"; do
  IFS='|' read -r name cmd regex <<< "$entry"
  for tool in ${TOOLS:-normal memcheck synccheck racecheck}; do
    out=$name-$tool
    if [ "$tool" = normal ]; then
      pre=()
    else
      pre=(/opt/cuda/bin/compute-sanitizer --tool "$tool" --error-exitcode 97 --kernel-name "regex=$regex")
      [ "$tool" = racecheck ] && pre+=(--racecheck-num-workers 1 --racecheck-memcpy-async no)
    fi
    systemd-run --user --scope --quiet --unit "san-$out-$(date +%s)" -p MemoryMax=${MEM:-40G} -p MemorySwapMax=0 \
      timeout --kill-after=30s 2400 "${pre[@]}" "$xtask" specialize "$cmd" --ptx "$ptx" --device 0 --output "$trial/$out.json" \
      > "$out.log" 2>&1
    echo "$out $?" >> exits.txt
  done
done
toks=$(cat "$work/tokens-story-128.txt")
for tool in memcheck synccheck; do
  out=model-$tool
  env MESH_SPECIALIZE_FP8_RESIDUAL_SCHEDULE=fused MESH_SPECIALIZE_PROMPT_ATTENTION=ninfer \
    systemd-run --user --scope --quiet --unit "san-$out-$(date +%s)" -p MemoryMax=${MEM:-40G} -p MemorySwapMax=0 \
    timeout --kill-after=30s 2400 /opt/cuda/bin/compute-sanitizer --tool "$tool" --error-exitcode 97 \
    "$xtask" specialize qwen-model-bench --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer --tokens "$toks" \
    --output-tokens 3 --repetitions 1 --ptx "$ptx" --device 0 --output "$trial/$out.json" > "$out.log" 2>&1
  echo "$out $?" >> exits.txt
done
sha256sum "$xtask" "$ptx" > hashes-after.txt
date -Is > finished.txt
