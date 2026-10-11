#!/usr/bin/env bash
# 2048-row chunked prefill timing and wide-NVFP4 equivalence on long prompts.
source /tmp/progress.sh
set -uo pipefail
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003
work=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927
xtask=$R/target/release/xtask
ptx=$R/target/specialize/probes.ptx
artifact=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
trial=$R/target/specialize/$1
umask 077
mkdir "$trial" || exit 2
cd "$trial"
sha256sum "$xtask" "$ptx" "$work/matched-prompts.json" "$0" > hashes.txt
for item in wiki-2k:2048 pg19-8k:8192; do
  p=${item%%:*}; n=${item##*:}
  jq -ec --arg name "$p" --argjson n "$n" \
    '.prompts[] | select(.name == $name and .token_count == $n) | .tokens' \
    "$work/matched-prompts.json" > "$p.json" || exit 3
done
for v in $(compgen -v | grep '^MESH_SPECIALIZE_' || true); do unset "$v"; done
source "$work/gpu-exclusive.sh"
gpu_exclusive_begin
declare -A env_of chunk_of
env_of[c512]=""; chunk_of[c512]=512
env_of[c2048]="MESH_SPECIALIZE_STREAM_MAX_ROWS=2048"; chunk_of[c2048]=2048
env_of[c2048base]="MESH_SPECIALIZE_STREAM_MAX_ROWS=2048 MESH_SPECIALIZE_NVFP4_PROFILE=baseline"; chunk_of[c2048base]=2048
env_of[d2048]=""; chunk_of[d2048]=2048
env_of[ws]="MESH_SPECIALIZE_NVFP4_TMA_WS=on"; chunk_of[ws]=2048
env_of[tma]="MESH_SPECIALIZE_NVFP4_SWIGLU_TMA_SCHEDULE=tma"; chunk_of[tma]=2048
env_of[latma]="MESH_SPECIALIZE_NVFP4_LINEAR_ADD_TMA_SCHEDULE=tma"; chunk_of[latma]=2048
env_of[fp8tma]="MESH_SPECIALIZE_FP8_PREFILL_TMA_SCHEDULE=tma"; chunk_of[fp8tma]=2048
env_of[a8]="MESH_SPECIALIZE_FP8_PREFILL_SCHEDULE=ninfer"; chunk_of[a8]=2048
env_of[a4]="MESH_SPECIALIZE_NVFP4_PREFILL_SCHEDULE=ninfer"; chunk_of[a4]=2048
env_of[gchunk]="MESH_SPECIALIZE_GDN_PREFILL_SCHEDULE=chunked"; chunk_of[gchunk]=2048
env_of[gsplit]="MESH_SPECIALIZE_GDN_GATING_SCHEDULE=split"; chunk_of[gsplit]=2048
env_of[swsplit]="MESH_SPECIALIZE_NVFP4_SWIGLU_PREFILL_SCHEDULE=split"; chunk_of[swsplit]=2048
env_of[lasplit]="MESH_SPECIALIZE_NVFP4_LINEAR_ADD_PREFILL_SCHEDULE=split"; chunk_of[lasplit]=2048
env_of[fswsplit]="MESH_SPECIALIZE_FP8_SWIGLU_PREFILL_SCHEDULE=split"; chunk_of[fswsplit]=2048
env_of[mmap]="MESH_SPECIALIZE_FP8_PREFILL_SCHEDULE=ninfer MESH_SPECIALIZE_NVFP4_PREFILL_SCHEDULE=ninfer"; chunk_of[mmap]=2048
env_of[ldm]="MESH_SPECIALIZE_NVFP4_TMA_LDM=on"; chunk_of[ldm]=2048
env_of[ldms]="MESH_SPECIALIZE_NVFP4_TMA_LDM=split"; chunk_of[ldms]=2048
env_of[mxf8]="MESH_SPECIALIZE_FP8_MMA=mxf8f6f4"; chunk_of[mxf8]=2048
env_of[headrun]="MESH_SPECIALIZE_PREFILL_CHUNK_HEAD=run"; chunk_of[headrun]=2048
env_of[combo]="MESH_SPECIALIZE_NVFP4_TMA_LDM=on MESH_SPECIALIZE_FP8_MMA=mxf8f6f4"; chunk_of[combo]=2048
for p in wiki-2k pg19-8k; do
  for round in 1 2; do
    if [ $round = 1 ]; then order="${ORDER:-c512 c2048 c2048base}"; else order=$(echo ${ORDER:-c512 c2048 c2048base} | tr ' ' '\n' | tac | tr '\n' ' '); fi
    for c in $order; do
      name=$c-$p-r$round
      prog "start $name"
      env ${env_of[$c]} systemd-run --user --scope --quiet --unit "chunk-$name-$(date +%s)" \
        -p MemoryMax=16G -p MemorySwapMax=0 timeout --kill-after=30s 1800 \
        "$xtask" specialize qwen-chunked-bench --artifact "$artifact" --tokens-file "$trial/$p.json" \
        --chunk-size ${chunk_of[$c]} --output-tokens 32 --repetitions 2 --ptx "$ptx" --device 0 \
        --output "$trial/$name.json" > "$name.log" 2>&1
      rc=$?; echo "$name $rc" >> exits.txt; prog "done $name exit=$rc"
    done
  done
done
date --iso-8601=seconds > finished.txt
