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
  "gdn|feature-gdn-ninfer-check|gdn_recurrent_ninfer"
  "proj|feature-projection-check|fp8_a16"
  "attn|attention-v2-check|attention_split"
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
sha256sum "$xtask" "$ptx" > hashes-after.txt
date -Is > finished.txt
