#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "${1:?usage: bash run-paged-explicit-graph.sh ROOT}" && pwd)
OUT=${EVIDENCE_ROOT:?set a new absolute EVIDENCE_ROOT}
[[ $OUT == /* ]]
mkdir "$OUT"
BUNDLE="$ROOT/paged-explicit-graph-bundle"
export TMPDIR="$ROOT/tmp/paged-explicit-graph" CUDA_CACHE_PATH="$ROOT/tmp/paged-explicit-graph/cuda"
export XDG_CACHE_HOME="$ROOT/tmp/paged-explicit-graph/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w "${GPU_LOCK_WAIT:-0}" 9
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
(( free >= 30000 ))
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$0" > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_STREAM_MAX_ROWS=2048
export MESH_SPECIALIZE_SESSION_ZERO=selective MESH_SPECIALIZE_BENCH_TIMING=raw-ids-v2
export MESH_SPECIALIZE_KV_DTYPE=bf16
for execution in stream graph; do
    for storage in dense paged; do
        printf 'PAGED_EXPLICIT_GRAPH_START execution=%s storage=%s\n' "$execution" "$storage"
        MESH_SPECIALIZE_EXECUTION="$execution" MESH_SPECIALIZE_CONTEXT_STORAGE="$storage" \
            timeout --kill-after=30s 1800 "$BUNDLE/xtask" specialize qwen-model-bench \
            --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
            --tokens "@$ROOT/inputs/story-128.txt" --output-tokens 64 --repetitions 2 \
            --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/$execution-$storage.json" --capacity 40960 \
            > "$OUT/$execution-$storage.log" 2>&1
        jq -e --arg storage "$storage" '.completed==true and all(.repetitions[];
            (.generated_token_ids|length)==64 and .final_cursor_past==169 and .state_storage.kind==$storage)' \
            "$OUT/$execution-$storage.json" >/dev/null
    done
done
jq -e -s '.[0].repetitions[0].generated_token_ids as $ids|
    all(.[];all(.repetitions[];.generated_token_ids==$ids)) and
    all(.[2:][].repetitions[];.state_storage.physical_mapped_bytes>0)' \
    "$OUT/stream-dense.json" "$OUT/stream-paged.json" "$OUT/graph-dense.json" "$OUT/graph-paged.json" >/dev/null
printf 'PAGED_EXPLICIT_GRAPH_IDENTITY_PASS\n'
