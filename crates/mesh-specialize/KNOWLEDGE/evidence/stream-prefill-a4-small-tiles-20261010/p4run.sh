#!/bin/bash
# P-4 small A4 tiles: off vs on, prompts of 32/64/96 rows cut from story-128.
source /tmp/progress.sh
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003
S=$R/target/specialize
work=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927
T=${T:-/tmp/p4a}
mkdir -p $T
bash /tmp/ptx.sh > $T/ptx.txt 2>&1; echo "ptx $?" >> $T/steps.txt
bash /tmp/tools.sh > $T/tools.txt 2>&1; echo "tools $?" >> $T/steps.txt
for v in $(env | grep -o '^MESH_SPECIALIZE_[A-Z0-9_]*'); do unset $v; done
source /home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927/gpu-exclusive.sh
gpu_exclusive_begin
all=$(cat $work/tokens-story-128.txt)
for n in 32 64 96; do
  toks=$(echo "$all" | tr ',' '\n' | head -n $n | paste -sd,)
  for arm in off on off2 on2; do
    case $arm in on*) e="MESH_SPECIALIZE_NVFP4_A4_SMALL=on";; *) e="";; esac
    prog "start $arm-$n"
    env $e systemd-run --user --scope --quiet -p MemoryMax=32G timeout 900 $R/target/release/xtask specialize qwen-model-bench \
      --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer --tokens "$toks" --output-tokens 32 --repetitions 2 \
      --ptx $S/probes.ptx --device 0 --output $T/$arm-$n.json > $T/$arm-$n.log 2>&1
    rc=$?; echo "$arm-$n $rc" >> $T/exits.txt; prog "done $arm-$n exit=$rc"
  done
done
echo "ninfer $(systemctl --user is-active ninfer-qwen38)" >> $T/steps.txt
date > $T/finished.txt
