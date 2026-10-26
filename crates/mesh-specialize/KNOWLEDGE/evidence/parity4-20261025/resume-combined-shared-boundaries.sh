#!/usr/bin/env bash
# Resume only three unrun combined boundary partitions; preserve completed BF16 eager evidence.
set -euo pipefail
ROOT=$(cd "${1:?usage: bash run-canonical-boundaries.sh ROOT}" && pwd)
OUT=${EVIDENCE_ROOT:?set a new absolute EVIDENCE_ROOT}
[[ $OUT == /* ]]
mkdir "$OUT"
BUNDLE="$ROOT/shared-swiglu-model-bundle"
PRIOR=/data/parity4-evidence-20261025/canonical-target-both-kv
RECOVERY=/data/parity4-evidence-20261025/combined-boundary-admission-recovery
jq -e '.all_passed==true and .cases==56 and .inference_repeated==false' "$RECOVERY/summary.json" >/dev/null
sha256sum --check "$RECOVERY/reports.sha256" > "$OUT/prior-reports-check.log"
export TMPDIR="$ROOT/tmp/combined-shared-boundaries" CUDA_CACHE_PATH="$ROOT/tmp/combined-shared-boundaries/cuda"
export XDG_CACHE_HOME="$ROOT/tmp/combined-shared-boundaries/cache"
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
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$ROOT/inputs/wiki-32k.txt" "$0" \
    "$ROOT/inputs/combined-boundary-admission.jq" "$RECOVERY/summary.json" > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_STREAM_MAX_ROWS=2048
export MESH_SPECIALIZE_CANONICAL_TARGET=on
export MESH_SPECIALIZE_CANONICAL_SHARED_DOWN=on MESH_SPECIALIZE_CANONICAL_SHARED_SWIGLU=on
for kv in bf16 fp8; do
    export MESH_SPECIALIZE_KV_DTYPE="$kv"
    for graph in off auto; do
        [[ $kv != bf16 || $graph != off ]] || continue
        export MESH_SPECIALIZE_DECODE_GRAPH="$graph" MESH_SPECIALIZE_VERIFY_GRAPH="$graph"
        "$BUNDLE/xtask" specialize qwen-prefill-boundary-check cases "$kv" "$graph" \
            --output "$OUT/$kv-$graph-cases.json" > "$OUT/$kv-$graph-cases.log" 2>&1
        jq -e 'length==56 and ([.[].prompt_tokens]|unique)==[1,2047,2048,2049,4096,8192,32767] and
            ([.[].path]|unique)==["fresh","fused","retained","retained_fused"] and
            ([.[].depth]|unique)==[1,4] and all(.[];.chunk_rows==2048 and .capacity==40960 and
                .output_tokens==(if .prompt_tokens>=8192 then 256 else 16 end))' "$OUT/$kv-$graph-cases.json" >/dev/null
        printf 'COMBINED_SHARED_BOUNDARY_START kv=%s graph=%s\n' "$kv" "$graph"
        timeout --kill-after=30s 14400 "$BUNDLE/xtask" specialize qwen-prefill-boundary-check \
            --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
            --tokens "@$ROOT/inputs/wiki-32k.txt" --ptx "$BUNDLE/probes.ptx" --device 0 \
            --cases "$OUT/$kv-$graph-cases.json" --output "$OUT/$kv-$graph" > "$OUT/$kv-$graph.log" 2>&1
        jq -e '.all_passed==true and .cases==56' "$OUT/$kv-$graph/summary.json" >/dev/null
        for report in "$OUT/$kv-$graph"/case-*.json; do
            jq -e -f "$ROOT/inputs/combined-boundary-admission.jq" "$report" >/dev/null
        done
        printf 'COMBINED_SHARED_BOUNDARY_PASS kv=%s graph=%s\n' "$kv" "$graph"
    done
done
jq -n '{complete:true,all_passed:true,required_cases:168,prior_cases:56,scope:"three remaining combined boundary partitions; join with checksum-bound recovered BF16 eager proof, not full quality or performance parity"}' > "$OUT/summary.json"
