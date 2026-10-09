#!/bin/bash
# Verify per-kernel profile: eager 2-row and 5-row verify forwards (graphs off) after an unprofiled prefill.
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
[ -n "${EXTRA:-}" ] && export $EXTRA
source "$work/gpu-exclusive.sh"
gpu_exclusive_begin
for p in ${PROMPTS:-story-128 pg19-512}; do
  MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_DECODE_GRAPH=off MESH_SPECIALIZE_VERIFY_GRAPH=off MESH_SPECIALIZE_STREAM_PROFILE=verify \
  systemd-run --user --scope --quiet --unit prof-ver-$p-$(date +%s) -p MemoryMax=32G -p MemorySwapMax=0 \
    timeout 1200 "$xtask" specialize qwen-model-bench --artifact "$artifact" \
    --tokens "$(cat "$work/tokens-$p.txt")" --output-tokens 16 --repetitions 1 \
    --ptx "$ptx" --device 0 --output "$trial/prof-$p.json" > "prof-$p.log" 2>&1
  echo "prof-$p $?" >> exits.txt
done
sha256sum "$xtask" "$ptx" > hashes-after.txt
date > finished.txt
