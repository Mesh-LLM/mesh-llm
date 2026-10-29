#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "${1:?usage: bash run-sampling-oracle.sh ROOT}" && pwd)
OUT=${EVIDENCE_ROOT:?set a new absolute EVIDENCE_ROOT}
[[ $OUT == /* ]]
mkdir "$OUT"
BUNDLE=${RUNTIME_BUNDLE:-$ROOT/runtime-oracle-bundle}
export TMPDIR="$ROOT/tmp/sampling-oracle" CUDA_CACHE_PATH="$ROOT/tmp/sampling-oracle/cuda"
export XDG_CACHE_HOME="$ROOT/tmp/sampling-oracle/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w "${GPU_LOCK_WAIT:-0}" 9
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
(( free >= 30000 ))
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$0" > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_STREAM_MAX_ROWS=2048
for kv in bf16 fp8; do
    export MESH_SPECIALIZE_KV_DTYPE="$kv"
    for seed in 42 99; do
        printf 'REAL_LOGIT_ORACLE_START kv=%s seed=%s\n' "$kv" "$seed"
        request=$(jq -nc --argjson seed "$seed" '{temperature:0.8,top_k:20,top_p:0.9,min_p:0.05,
            presence_penalty:0.1,frequency_penalty:0.1,seed:$seed}')
        MESH_SPECIALIZE_SAMPLING="$request" MESH_SPECIALIZE_SAMPLING_CHECK=on \
            timeout --kill-after=15s 1800 "$BUNDLE/xtask" specialize qwen-model-bench \
            --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
            --tokens "@$ROOT/inputs/story-128.txt" --output-tokens 16 --repetitions 1 \
            --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/$kv-$seed.json" --capacity 40960 \
            > "$OUT/$kv-$seed.log" 2>&1
        jq -e '.completed==true and .execution.sampling.sampled_outputs==16 and
            .execution.sampling.independent_probability_check.enabled==true and
            (.execution.sampling.independent_probability_check.rows|length)==16 and
            all(.execution.sampling.independent_probability_check.rows[];
                .vocabulary==248320 and .support_mismatches==0 and .support>0 and .support<=20 and
                .max_absolute_error<=1e-12 and (.logits_sha256_le_bf16|length)==64)' "$OUT/$kv-$seed.json" >/dev/null
        printf 'REAL_LOGIT_ORACLE_PASS kv=%s seed=%s\n' "$kv" "$seed"
    done
    jq -e -s '.[0].repetitions[0].generated_token_ids!=.[1].repetitions[0].generated_token_ids' \
        "$OUT/$kv-42.json" "$OUT/$kv-99.json" >/dev/null
done
