#!/bin/bash
# Decode per-kernel profile: eager M=1 decode (graph off), 8 profiled tokens after an unprofiled prefill.
source /tmp/progress.sh
set -u
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003
work=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927
artifact=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
trial=$R/target/specialize/$1
umask 077
mkdir "$trial" || exit 1
cd "$trial" || exit 1
cp "$0" .
xtask=$R/target/release/xtask
ptx=$R/target/specialize/probes.ptx
sha256sum "$xtask" "$ptx" "$work/tokens-story-128.txt" "$work/tokens-pg19-512.txt" > hashes.txt
for v in $(env | grep -o '^MESH_SPECIALIZE_[A-Z0-9_]*'); do unset "$v"; done
source "$work/gpu-exclusive.sh"
gpu_exclusive_begin
for p in ${PROMPTS:-story-128 pg19-512}; do
  prog "start prof-$p"
  MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_DECODE_GRAPH=off MESH_SPECIALIZE_STREAM_PROFILE=decode \
  systemd-run --user --scope --quiet --unit prof-dec-$p-$(date +%s) -p MemoryMax=32G -p MemorySwapMax=0 \
    timeout 1200 "$xtask" specialize qwen-model-bench --artifact "$artifact" \
    --tokens "$(cat "$work/tokens-$p.txt")" --output-tokens 16 --repetitions 1 \
    --ptx "$ptx" --device 0 --output "$trial/prof-$p.json" > "prof-$p.log" 2>&1
  rc=$?; echo "prof-$p $rc" >> exits.txt; prog "done prof-$p exit=$rc"
done
sha256sum "$xtask" "$ptx" > hashes-after.txt
date > finished.txt
