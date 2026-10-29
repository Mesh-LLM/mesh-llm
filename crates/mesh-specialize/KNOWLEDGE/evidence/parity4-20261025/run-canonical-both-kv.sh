#!/usr/bin/env bash
# Bounded original failures plus longer continuation, no output-budget waiver.
set -euo pipefail
ROOT=$(cd "${1:?usage: bash run-canonical-both-kv.sh ROOT}" && pwd)
OUT=${EVIDENCE_ROOT:?set a new absolute EVIDENCE_ROOT}
[[ $OUT == /* ]]
mkdir "$OUT"
BUNDLE="$ROOT/runtime-score-bundle"
export TMPDIR="$ROOT/tmp/canonical-both-kv" CUDA_CACHE_PATH="$ROOT/tmp/canonical-both-kv/cuda"
export XDG_CACHE_HOME="$ROOT/tmp/canonical-both-kv/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w "${GPU_LOCK_WAIT:-0}" 9
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
(( free >= 30000 ))
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$ROOT/inputs/wiki-32k.txt" "$0" > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_STREAM_MAX_ROWS=2048
export MESH_SPECIALIZE_CANONICAL_TARGET=on
for kv in bf16 fp8; do
    export MESH_SPECIALIZE_KV_DTYPE="$kv"
    for graph in off auto; do
        export MESH_SPECIALIZE_DECODE_GRAPH="$graph" MESH_SPECIALIZE_VERIFY_GRAPH="$graph"
        jq -n --arg kv "$kv" --arg graph "$graph" '[
            [2047,8192][] as $n | [1,4][] as $depth | ["fresh","retained_fused"][] as $path |
            {prompt_tokens:$n,chunk_rows:2048,capacity:40960,
             output_tokens:(if $n==8192 then 256 else 16 end),
             path:$path,depth:$depth,graph:$graph,kv:$kv,failure:"none",stop_tokens:[]}]' > "$OUT/$kv-$graph-cases.json"
        printf 'CANONICAL_BOTH_KV_START kv=%s graph=%s\n' "$kv" "$graph"
        timeout --kill-after=15s 3600 "$BUNDLE/xtask" specialize qwen-prefill-boundary-check \
            --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
            --tokens "@$ROOT/inputs/wiki-32k.txt" --ptx "$BUNDLE/probes.ptx" --device 0 \
            --cases "$OUT/$kv-$graph-cases.json" --output "$OUT/$kv-$graph" > "$OUT/$kv-$graph.log" 2>&1
        jq -e '.all_passed == true and .cases == 8' "$OUT/$kv-$graph/summary.json" >/dev/null
        for case in "$OUT/$kv-$graph"/case-*.json; do
            jq -e '.all_passed == true and .execution.canonical_target.enabled == true and
                .execution.canonical_target.projection_mlp_conv_enqueues > 0 and
                (if .request.kv=="bf16" then .execution.split_attention.canonical_enqueues > 0
                 else .execution.kv_fp8_direct.canonical_enqueues > 0 end)' "$case" >/dev/null
        done
        printf 'CANONICAL_BOTH_KV_PASS kv=%s graph=%s\n' "$kv" "$graph"
    done
done
