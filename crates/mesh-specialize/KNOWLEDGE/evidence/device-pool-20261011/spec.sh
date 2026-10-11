#!/usr/bin/env bash
# usage: ORDER="name=ENV..." bash /tmp/spec.sh ; entries separated by space, env joined with ','
source /tmp/progress.sh
set -u
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003
work=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927
T=${T:-/tmp/spec-$(date +%H%M%S)}
mkdir -p "$T"
for v in $(env | grep -o '^MESH_SPECIALIZE_[A-Z_]*'); do unset "$v"; done
source $work/gpu-exclusive.sh
gpu_exclusive_begin
for entry in ${ORDER}; do
  n=${entry%%=*}; e=${entry#*=}; [ "$e" = "$entry" ] && e=""
  for p in ${PROMPTS:-pg19-512 story-128}; do
    prog "start $n-$p"
    env ${e//,/ } MESH_SPECIALIZE_SPECULATION=${SPEC:-mtp4} systemd-run --user --scope --quiet -p MemoryMax=32G timeout 900 \
      $R/target/release/xtask specialize qwen-model-bench --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
      --tokens "$(cat $work/tokens-$p.txt)" --output-tokens ${OUT:-64} --repetitions 1 \
      --ptx $R/target/specialize/probes.ptx --device 0 --output $T/$n-$p.json > $T/$n-$p.log 2>&1
    rc=$?; line="$n $p exit=$rc $(jq -c '[.. | objects | select(has("decode_tokens_per_second") or has("verify_argmax_chain_equal")) | {d:.decode_tokens_per_second, c:.verify_argmax_chain_equal, a:.acceptance_rate}] | .[0:3]' $T/$n-$p.json 2>/dev/null)"; echo "$line"; prog "done $line"
  done
done
echo "T=$T"
