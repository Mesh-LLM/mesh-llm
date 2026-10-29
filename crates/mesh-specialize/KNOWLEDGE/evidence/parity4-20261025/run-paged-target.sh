#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "${1:?usage: bash run-paged-target.sh ROOT}" && pwd)
OUT=${EVIDENCE_ROOT:?set a new absolute EVIDENCE_ROOT}
[[ $OUT == /* ]]
mkdir "$OUT"
BUNDLE="$ROOT/paged-target-bundle"
export TMPDIR="$ROOT/tmp/paged-target" CUDA_CACHE_PATH="$ROOT/tmp/paged-target/cuda"
export XDG_CACHE_HOME="$ROOT/tmp/paged-target/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w "${GPU_LOCK_WAIT:-0}" 9
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
(( free >= 30000 ))
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$0" > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_STREAM_MAX_ROWS=2048
export MESH_SPECIALIZE_SESSION_ZERO=selective MESH_SPECIALIZE_BENCH_TIMING=raw-ids-v2
for kv in bf16 fp8; do
    export MESH_SPECIALIZE_KV_DTYPE="$kv"
    for graph in off auto; do
        export MESH_SPECIALIZE_DECODE_GRAPH="$graph" MESH_SPECIALIZE_VERIFY_GRAPH="$graph"
        for storage in dense paged; do
            printf 'PAGED_TARGET_START kv=%s graph=%s storage=%s\n' "$kv" "$graph" "$storage"
            MESH_SPECIALIZE_CONTEXT_STORAGE="$storage" timeout --kill-after=30s 1800 \
                "$BUNDLE/xtask" specialize qwen-model-bench \
                --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
                --tokens "@$ROOT/inputs/story-128.txt" --output-tokens 32 --repetitions 2 \
                --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/$kv-$graph-$storage.json" --capacity 40960 \
                > "$OUT/$kv-$graph-$storage.log" 2>&1
            jq -e --arg storage "$storage" '.completed==true and
                all(.repetitions[];(.generated_token_ids|length)==32 and .final_cursor_past==137 and
                    .state_storage.kind==$storage and .state_storage.physical_mapped_bytes>0 and
                    (if $storage=="paged" then .state_storage.physical_mapped_bytes < .state_storage.logical_bytes/2
                     else .state_storage.physical_mapped_bytes==.state_storage.logical_bytes end))' "$OUT/$kv-$graph-$storage.json" >/dev/null
        done
        jq -e -s '.[0] as $dense|.[1] as $paged|
            all(range(0;2);. as $i|$dense.repetitions[$i].generated_token_ids==$paged.repetitions[$i].generated_token_ids)' \
            "$OUT/$kv-$graph-dense.json" "$OUT/$kv-$graph-paged.json" >/dev/null
        printf 'PAGED_TARGET_IDENTITY_PASS kv=%s graph=%s\n' "$kv" "$graph"
    done
done
