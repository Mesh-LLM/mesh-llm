#!/usr/bin/env bash
# D-step quick check: 256-token decode md5 vs baselines + decode profile.
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003
S=$R/target/specialize
work=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927
T=${T:-/tmp/d1}
mkdir -p $T
for v in $(env | grep -o '^MESH_SPECIALIZE_[A-Z0-9_]*'); do unset $v; done
source $work/gpu-exclusive.sh
gpu_exclusive_begin
for p in story-128 pg19-512; do
  systemd-run --user --scope --quiet -p MemoryMax=32G timeout 900 $R/target/release/xtask specialize qwen-model-bench \
    --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer --tokens "$(cat $work/tokens-$p.txt)" \
    --output-tokens 256 --repetitions 1 --ptx $S/probes.ptx --device 0 --output $T/tok-$p.json > $T/tok-$p.log 2>&1
  echo "tok-$p $?" >> $T/exits.txt
done
cd $S && bash $S/prof-decode-20261008.sh ${PT:-d1-prof-20261009} > $T/prof.log 2>&1
echo "prof $?" >> $T/exits.txt
date > $T/finished.txt
