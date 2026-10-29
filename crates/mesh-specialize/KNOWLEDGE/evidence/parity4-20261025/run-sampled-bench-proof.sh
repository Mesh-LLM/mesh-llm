#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "${1:?usage: bash run-sampled-bench-proof.sh ROOT}" && pwd)
OUT=${EVIDENCE_ROOT:?set a new absolute EVIDENCE_ROOT}
[[ $OUT == /* ]]
mkdir "$OUT"
BUNDLE="$ROOT/sampled-bench-bundle"
export TMPDIR="$ROOT/tmp/sampled-bench" CUDA_CACHE_PATH="$ROOT/tmp/sampled-bench/cuda"
export XDG_CACHE_HOME="$ROOT/tmp/sampled-bench/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w "${GPU_LOCK_WAIT:-0}" 9
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
(( free >= 30000 ))
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$0" > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_STREAM_MAX_ROWS=2048
export MESH_SPECIALIZE_DECODE_GRAPH=off MESH_SPECIALIZE_VERIFY_GRAPH=off
export MESH_SPECIALIZE_SAMPLING='{"temperature":0.8,"top_k":20,"top_p":0.9,"min_p":0.05,"presence_penalty":0.1,"frequency_penalty":0.1,"seed":42}'
for kv in bf16 fp8; do
    export MESH_SPECIALIZE_KV_DTYPE="$kv"
    for depth in 1 4; do
        printf 'SAMPLED_BENCH_START kv=%s depth=%s\n' "$kv" "$depth"
        MESH_SPECIALIZE_SPECULATION="mtp$depth" timeout --kill-after=30s 3600 \
            "$BUNDLE/xtask" specialize qwen-model-bench \
            --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
            --tokens "@$ROOT/inputs/story-128.txt" --output-tokens 16 --repetitions 2 \
            --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/$kv-$depth.json" --capacity 40960 \
            > "$OUT/$kv-$depth.log" 2>&1
        jq -e '.completed==true and .gpu_greedy==false and .execution.stochastic_native_mtp==true and
            (.repetitions|length)==2 and
            all(.repetitions[];(.generated_token_ids|length)==16 and .final_cursor_past==121 and
                .stochastic.counts.target_forwards==121 and .stochastic.counts.proposal_draws>0 and
                .stochastic.counts.draft_logit_downloads>0) and
            .repetitions[0].generated_token_ids==.repetitions[1].generated_token_ids and
            .repetitions[0].stochastic.rounds==.repetitions[1].stochastic.rounds' "$OUT/$kv-$depth.json" >/dev/null
        printf 'SAMPLED_BENCH_PASS kv=%s depth=%s\n' "$kv" "$depth"
    done
done
