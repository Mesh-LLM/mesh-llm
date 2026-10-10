#!/bin/bash
# TMA SwiGLU prefill A/B: default (cp-async) vs MESH_SPECIALIZE_NVFP4_LINEAR_ADD_TMA_SCHEDULE=tma.
source /tmp/progress.sh
set -u
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003
work=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927
T=${T:-/tmp/tma1}
mkdir -p $T
for v in $(env | grep -o '^MESH_SPECIALIZE_[A-Z0-9_]*'); do unset $v; done
source $work/gpu-exclusive.sh
gpu_exclusive_begin
for p in ${PROMPTS:-pg19-512}; do
  for n in cp tma cp2 tma2; do
    case $n in tma*) e="MESH_SPECIALIZE_NVFP4_LINEAR_ADD_TMA128=on";; *) e="MESH_SPECIALIZE_NVFP4_LINEAR_ADD_TMA128=off";; esac
    prog "start $n-$p"
    env $e systemd-run --user --scope --quiet -p MemoryMax=32G timeout 900 $R/target/release/xtask specialize qwen-model-bench \
      --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer --tokens "$(cat $work/tokens-$p.txt)" \
      --output-tokens ${OUT:-32} --repetitions 2 --ptx $R/target/specialize/probes.ptx --device 0 \
      --output $T/$n-$p.json > $T/$n-$p.log 2>&1
    rc=$?; echo "$n-$p $rc" >> $T/exits.txt; prog "done $n-$p exit=$rc"
  done
done
date > $T/finished.txt
