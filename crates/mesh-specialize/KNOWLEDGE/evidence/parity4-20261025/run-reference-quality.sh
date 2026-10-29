#!/usr/bin/env bash
# Existing pinned NInfer scoring tool; no external adapter or source modification.
set -euo pipefail
ROOT=$(cd "${1:?usage: bash run-reference-quality.sh ROOT}" && pwd)
OUT=${EVIDENCE_ROOT:?set a new absolute EVIDENCE_ROOT}
[[ $OUT == /* ]]
mkdir "$OUT"
NI=/home/ndizazzo/dev/oss/ninfer-dev-2c94555b
PPL="$NI/build/rtx5090-dev/apps/ninfer-perplexity"
MODEL=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
CORPUS=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927/ppl-slice/manifest.json
export TMPDIR="$ROOT/tmp/reference-quality" CUDA_CACHE_PATH="$ROOT/tmp/reference-quality/cuda"
export XDG_CACHE_HOME="$ROOT/tmp/reference-quality/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w "${GPU_LOCK_WAIT:-0}" 9
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
[[ $(git -C "$NI" rev-parse HEAD) == 2c94555b8a74c3feff25df8a50b767c22961e559 ]]
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
(( free >= 30000 ))
sha256sum "$PPL" "$MODEL" "$CORPUS" "$0" > "$OUT/inputs.sha256"
export CUDA_VISIBLE_DEVICES=0
for kv in bf16 fp8; do
    for context in 512 4096 8192; do
        stride=$((context/2))
        name="ppl-$kv-c$context-s$stride"
        printf 'PINNED_REFERENCE_QUALITY_START cell=%s\n' "$name"
        timeout --kill-after=15s 1800 "$PPL" "$MODEL" --corpus "$CORPUS" \
            --context "$context" --stride "$stride" --kv-dtype "$kv" --device 0 \
            --output "$OUT/$name" > "$OUT/$name.log" 2>&1
        jq -e --arg kv "$kv" --argjson context "$context" --argjson stride "$stride" '
            .overall.scored_tokens==49148 and (.streams|length)==4 and
            .execution.context_tokens==$context and .execution.stride_tokens==$stride and
            (.execution.kv_dtype==$kv or ($kv=="fp8" and .execution.kv_dtype=="fp8-e4m3-r256"))' \
            "$OUT/$name/report.json" >/dev/null
        printf 'PINNED_REFERENCE_QUALITY_PASS cell=%s\n' "$name"
    done
done
sha256sum --check "$OUT/inputs.sha256" > "$OUT/input-recheck.txt"
