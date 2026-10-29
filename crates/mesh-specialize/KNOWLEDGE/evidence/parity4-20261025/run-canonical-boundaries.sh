#!/usr/bin/env bash
# Full literal head-equivalence boundary matrix, with canonical verify explicit.
set -euo pipefail
ROOT=$(cd "${1:?usage: bash run-canonical-boundaries.sh ROOT}" && pwd)
OUT=${EVIDENCE_ROOT:?set a new absolute EVIDENCE_ROOT}
[[ $OUT == /* ]]
mkdir "$OUT"
BUNDLE="$ROOT/boundary-storage-bundle"
PRIOR=/data/parity4-evidence-20261025/canonical-target-both-kv
export TMPDIR="$ROOT/tmp/canonical-boundaries" CUDA_CACHE_PATH="$ROOT/tmp/canonical-boundaries/cuda"
export XDG_CACHE_HOME="$ROOT/tmp/canonical-boundaries/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w "${GPU_LOCK_WAIT:-0}" 9
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
(( free >= 30000 ))
available=$(df -B1 --output=avail "$OUT" | tr -cd '0-9\n' | tr -d '\n')
(( available >= 250000000000 ))
for kv in bf16 fp8; do
    for graph in off auto; do
        jq -e '.all_passed==true and .cases==8' "$PRIOR/$kv-$graph/summary.json" >/dev/null
    done
done
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$ROOT/inputs/wiki-32k.txt" "$0" > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_STREAM_MAX_ROWS=2048
export MESH_SPECIALIZE_CANONICAL_TARGET=on
for kv in bf16 fp8; do
    export MESH_SPECIALIZE_KV_DTYPE="$kv"
    for graph in off auto; do
        export MESH_SPECIALIZE_DECODE_GRAPH="$graph" MESH_SPECIALIZE_VERIFY_GRAPH="$graph"
        "$BUNDLE/xtask" specialize qwen-prefill-boundary-check cases "$kv" "$graph" \
            --output "$OUT/$kv-$graph-cases.json" > "$OUT/$kv-$graph-cases.log" 2>&1
        jq -e 'length==56 and ([.[].prompt_tokens]|unique)==[1,2047,2048,2049,4096,8192,32767] and
            ([.[].path]|unique)==["fresh","fused","retained","retained_fused"] and
            ([.[].depth]|unique)==[1,4] and all(.[];.chunk_rows==2048 and .capacity==40960 and
                .output_tokens==(if .prompt_tokens>=8192 then 256 else 16 end))' "$OUT/$kv-$graph-cases.json" >/dev/null
        printf 'CANONICAL_FULL_BOUNDARY_START kv=%s graph=%s\n' "$kv" "$graph"
        timeout --kill-after=30s 14400 "$BUNDLE/xtask" specialize qwen-prefill-boundary-check \
            --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
            --tokens "@$ROOT/inputs/wiki-32k.txt" --ptx "$BUNDLE/probes.ptx" --device 0 \
            --cases "$OUT/$kv-$graph-cases.json" --output "$OUT/$kv-$graph" > "$OUT/$kv-$graph.log" 2>&1
        jq -e '.all_passed==true and .cases==56' "$OUT/$kv-$graph/summary.json" >/dev/null
        printf 'CANONICAL_FULL_BOUNDARY_PASS kv=%s graph=%s\n' "$kv" "$graph"
    done
done
jq -n '{complete:true,all_passed:true,required_cases:224,scope:"full literal head boundary matrix; not full quality or performance parity"}' > "$OUT/summary.json"
