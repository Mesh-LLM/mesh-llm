#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "${1:?usage: bash run-paged-fork.sh ROOT}" && pwd)
OUT=${EVIDENCE_ROOT:?set a new absolute EVIDENCE_ROOT}
[[ $OUT == /* ]]
mkdir "$OUT"
BUNDLE="$ROOT/paged-fork-bundle"
export TMPDIR="$ROOT/tmp/paged-fork" CUDA_CACHE_PATH="$ROOT/tmp/paged-fork/cuda"
export XDG_CACHE_HOME="$ROOT/tmp/paged-fork/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w "${GPU_LOCK_WAIT:-0}" 9
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
(( free >= 30000 ))
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$0" > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_STREAM_MAX_ROWS=2048
export MESH_SPECIALIZE_CONTEXT_STORAGE=paged MESH_SPECIALIZE_SESSION_ZERO=selective
for kv in bf16 fp8; do
    export MESH_SPECIALIZE_KV_DTYPE="$kv"
    for graph in off auto; do
        export MESH_SPECIALIZE_DECODE_GRAPH="$graph" MESH_SPECIALIZE_VERIFY_GRAPH="$graph"
        jq -n --arg kv "$kv" --arg graph "$graph" '[{prompt_tokens:9,chunk_rows:2048,
            capacity:40960,output_tokens:2,path:"fresh",depth:1,graph:$graph,kv:$kv,
            failure:"none",stop_tokens:[]}]' > "$OUT/$kv-$graph-cases.json"
        printf 'PAGED_FORK_START kv=%s graph=%s\n' "$kv" "$graph"
        MESH_SPECIALIZE_BOUNDARY_CONTEXT_STATE=on MESH_SPECIALIZE_BOUNDARY_PREFIX=on \
            timeout --kill-after=30s 1800 "$BUNDLE/xtask" specialize qwen-prefill-boundary-check \
            --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
            --tokens "@$ROOT/inputs/pg19-8k.txt" --ptx "$BUNDLE/probes.ptx" --device 0 \
            --cases "$OUT/$kv-$graph-cases.json" --output "$OUT/$kv-$graph" > "$OUT/$kv-$graph.log" 2>&1
        jq -e '.all_passed==true and .context_state.all_passed==true and
            .context_state.initial_storage.kind=="paged" and .context_state.final_storage.kind=="paged" and
            .context_state.initial_storage.physical_mapped_bytes<.context_state.initial_storage.logical_bytes/2 and
            .context_state.defined_state_equal==true and .context_state.continuation_logits_exact==true and
            .context_state.independent_owners==true and .context_state.stable_addresses==true and
            .prefix.all_passed==true and .prefix.evicted_before_continuation==true and .prefix.cache_hits==3' \
            "$OUT/$kv-$graph/case-0000.json" >/dev/null
        printf 'PAGED_FORK_PASS kv=%s graph=%s\n' "$kv" "$graph"
    done
done
