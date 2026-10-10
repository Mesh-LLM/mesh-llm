#!/usr/bin/env bash
# Untimed per-kernel prefill profile on the default stream path (MESH_SPECIALIZE_STREAM_PROFILE=prefill).
set -uo pipefail
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003
work=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927
artifact=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
trial="$R/target/specialize/$1"
wait_for="${WAIT_FOR:-}"
if [ -n "$wait_for" ]; then
  while [ ! -e "$R/target/specialize/$wait_for/finished.txt" ]; do sleep 60; done
fi
umask 077
mkdir "$trial" || exit 2
cd "$trial" || exit 2
cp "$R/target/release/xtask" xtask; cp "$R/target/specialize/probes.ptx" probes.ptx
jq -ec '.prompts[] | select(.name == "wiki-2k" and .token_count == 2048) | .tokens | map(tostring) | join(",")' -r \
  "$work/matched-prompts.json" > tokens-wiki-2k.txt || exit 3
cp "$work/tokens-story-128.txt" "$work/tokens-pg19-512.txt" .
sha256sum xtask probes.ptx tokens-*.txt "$0" > hashes.txt
for v in $(compgen -v | grep '^MESH_SPECIALIZE_' || true); do unset "$v"; done
[ -n "${EXTRA:-}" ] && export $EXTRA
source "$work/gpu-exclusive.sh"
gpu_exclusive_begin
for p in ${PROMPTS:-story-128 pg19-512 wiki-2k}; do
  env MESH_SPECIALIZE_STREAM_PROFILE=prefill systemd-run --user --scope --quiet --unit "prof-$p-$(date +%s)" \
    -p MemoryMax=32G -p MemorySwapMax=0 timeout --kill-after=30s 1800 \
    ./xtask specialize qwen-model-bench --artifact "$artifact" --tokens "$(cat tokens-$p.txt)" \
    --output-tokens 8 --repetitions 1 --ptx probes.ptx --device 0 --output "$trial/prof-$p.json" > "prof-$p.log" 2>&1
  echo "prof-$p $?" >> exits.txt
done
sha256sum xtask probes.ptx > hashes-after.txt
rm -f xtask probes.ptx
date -Is > finished.txt
