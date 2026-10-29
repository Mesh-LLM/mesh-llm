#!/usr/bin/env bash
# Early diagnostic only. Full seven-pair reference parity remains separate.
set -euo pipefail
ROOT=$(cd "${1:?usage: bash run-canonical-pairs.sh ROOT}" && pwd)
OUT=${EVIDENCE_ROOT:?set a new absolute EVIDENCE_ROOT}
[[ $OUT == /* ]]
mkdir "$OUT"
BUNDLE=${RUNTIME_BUNDLE:-$ROOT/canonical-safety-bundle}
export TMPDIR="$ROOT/tmp/canonical-pairs" CUDA_CACHE_PATH="$ROOT/tmp/canonical-pairs/cuda"
export XDG_CACHE_HOME="$ROOT/tmp/canonical-pairs/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w "${GPU_LOCK_WAIT:-0}" 9
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
(( free >= 30000 ))
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$ROOT/inputs/pg19-8k.txt" "$0" > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_KV_DTYPE=fp8
export MESH_SPECIALIZE_STREAM_MAX_ROWS=2048 MESH_SPECIALIZE_SPECULATION=mtp4
export MESH_SPECIALIZE_BENCH_TIMING=raw-ids-v2
for pair in 0 1; do
    order=(off on)
    [[ $pair == 0 ]] || order=(on off)
    for arm in "${order[@]}"; do
        printf 'CANONICAL_PAIR_START pair=%s arm=%s\n' "$pair" "$arm"
        MESH_SPECIALIZE_CANONICAL_TARGET="$arm" timeout --kill-after=15s 1800 \
            "$BUNDLE/xtask" specialize qwen-model-bench \
            --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
            --tokens "@$ROOT/inputs/pg19-8k.txt" --output-tokens 256 --repetitions 1 \
            --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/$pair-$arm.json" \
            --capacity 40960 > "$OUT/$pair-$arm.log" 2>&1
        jq -e --arg arm "$arm" '.completed == true and
            (.repetitions[0].generated_token_ids|length)==256 and
            .execution.stream_forward.canonical_target.enabled == ($arm=="on")' "$OUT/$pair-$arm.json" >/dev/null
        printf 'CANONICAL_PAIR_PASS pair=%s arm=%s\n' "$pair" "$arm"
    done
done
