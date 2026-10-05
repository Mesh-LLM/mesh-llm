#!/usr/bin/env bash
set -u
D=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003/target/specialize/n5check-20261005-a
work=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927
cd "$D"
for v in $(env | grep -o "^MESH_SPECIALIZE_[A-Z0-9_]*"); do unset "$v"; done
source "$work/gpu-exclusive.sh"; gpu_exclusive_begin
systemd-run --user --scope --quiet --unit n5check-20261005-a-$(date +%s) -p MemoryMax=32G -p MemorySwapMax=0 timeout --kill-after=30s 2400 \
  "$D/xtask" specialize native-mtp-forward-check --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
  --fixture /home/ndizazzo/dev/mesh/issue1393-q4-snapshot-20260930/target-batch-fixture-20260930.json \
  --ptx "$D/probes.ptx" --device 0 --output "$D/report.json" > run.log 2>&1
echo $? > exit-status.txt
