#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "${1:?usage: bash run-stochastic-proof.sh ROOT}" && pwd)
OUT=${EVIDENCE_ROOT:?set a new absolute EVIDENCE_ROOT}
[[ $OUT == /* ]]
mkdir "$OUT"
BUNDLE="$ROOT/stochastic-runtime-bundle"
export TMPDIR="$ROOT/tmp/stochastic-proof" CUDA_CACHE_PATH="$ROOT/tmp/stochastic-proof/cuda"
export XDG_CACHE_HOME="$ROOT/tmp/stochastic-proof/cache"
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
    jq -n --arg kv "$kv" '[ [1,4][] as $depth | {prompt_tokens:9,chunk_rows:2048,
        capacity:40960,output_tokens:16,path:"fresh",depth:$depth,graph:"off",kv:$kv,
        failure:"none",stop_tokens:[]}]' > "$OUT/$kv-cases.json"
    printf 'STOCHASTIC_MODEL_START kv=%s\n' "$kv"
    MESH_SPECIALIZE_BOUNDARY_STOCHASTIC=on timeout --kill-after=30s 3600 \
        "$BUNDLE/xtask" specialize qwen-prefill-boundary-check \
        --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
        --tokens "@$ROOT/inputs/pg19-8k.txt" --ptx "$BUNDLE/probes.ptx" --device 0 \
        --cases "$OUT/$kv-cases.json" --output "$OUT/$kv" > "$OUT/$kv.log" 2>&1
    jq -e '.all_passed==true and .cases==2' "$OUT/$kv/summary.json" >/dev/null
    for report in "$OUT/$kv"/case-*.json; do
        jq -e '.all_passed==true and .stochastic.all_passed==true and .stochastic.replay_exact==true and
            .stochastic.run.mapping.injective==true and .stochastic.run.mapping.rows==131072 and
            .stochastic.run.target_past==24 and (.stochastic.run.tokens|length)==16 and
            .stochastic.run.counts.target_forwards==24 and .stochastic.run.counts.proposal_draws>0 and
            .stochastic.run.counts.verification_draws==(.stochastic.run.counts.proposal_draws*2) and
            .stochastic.run.counts.rebuilds>0 and .stochastic.run.counts.draft_logit_downloads>0 and
            .stochastic.run.counts==.stochastic.replay.counts and
            .stochastic.run.tokens==.stochastic.replay.tokens' "$report" >/dev/null
    done
    printf 'STOCHASTIC_MODEL_PASS kv=%s\n' "$kv"
done
