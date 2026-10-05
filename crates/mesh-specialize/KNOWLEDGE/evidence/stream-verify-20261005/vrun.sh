#!/usr/bin/env bash
set -u
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003
D=$R/target/specialize/verify-20261005-a
work=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927
mkdir -p "$D"; cd "$D"
cp $R/target/release/xtask $R/target/specialize/probes.ptx .
sha256sum xtask probes.ptx > hashes.txt
for v in $(env | grep -o "^MESH_SPECIALIZE_[A-Z0-9_]*"); do unset "$v"; done
toks=$(cat $work/tokens-story-128.txt)
source "$work/gpu-exclusive.sh"; gpu_exclusive_begin
for d in 1 4; do
systemd-run --user --scope --quiet --unit verify-d$d-$(date +%s) -p MemoryMax=32G -p MemorySwapMax=0 timeout --kill-after=30s 2400 \
  "$D/xtask" specialize qwen-stream-verify-check --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
  --tokens "$toks" --depth $d --ptx "$D/probes.ptx" --device 0 --output "$D/depth$d.json" > depth$d.log 2>&1
echo "depth$d $?" >> exits.txt
done
date > finished.txt
