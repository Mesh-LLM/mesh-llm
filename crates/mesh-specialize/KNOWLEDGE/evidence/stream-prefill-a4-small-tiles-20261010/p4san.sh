#!/bin/bash
# P-4 sanitizers: small A4 tiles (t32, t64) at 32- and 64-row prompts cut from story-128.
source /tmp/progress.sh
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003
S=$R/target/specialize
work=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927
T=${T:-$S/p4-san-20261010}
mkdir -p $T
bash /tmp/tools.sh > $T/tools.txt 2>&1; echo "tools $?" >> $T/steps.txt
sha256sum $R/target/release/xtask $S/probes.ptx > $T/hashes.txt
for v in $(env | grep -o '^MESH_SPECIALIZE_[A-Z0-9_]*'); do unset $v; done
export MESH_SPECIALIZE_NVFP4_A4_SMALL=on
source $work/gpu-exclusive.sh
gpu_exclusive_begin
all=$(cat $work/tokens-story-128.txt)
for n in 32 64; do
  toks=$(echo "$all" | tr ',' '\n' | head -n $n | paste -sd,)
  for tool in memcheck synccheck racecheck; do
    extra=()
    [ "$tool" = racecheck ] && extra=(--racecheck-num-workers 1 --racecheck-memcpy-async no)
    prog "start $tool-$n"
    systemd-run --user --scope --quiet -p MemoryMax=48G -p MemorySwapMax=0 \
      timeout --kill-after=30s 5400 /opt/cuda/bin/compute-sanitizer --tool $tool --error-exitcode 97 \
      --kernel-name "regex=nvfp4_a4_(swiglu|linear_add)_prefill_t(32|64)" "${extra[@]}" \
      $R/target/release/xtask specialize qwen-model-bench --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
      --tokens "$toks" --output-tokens 4 --repetitions 1 --ptx $S/probes.ptx --device 0 \
      --output $T/$tool-$n.json > $T/$tool-$n.log 2>&1
    rc=$?; echo "$tool-$n $rc" >> $T/exits.txt; prog "done $tool-$n exit=$rc"
  done
done
systemctl --user start ninfer-qwen38
echo "ninfer $(systemctl --user is-active ninfer-qwen38)" >> $T/steps.txt
date > $T/finished.txt
