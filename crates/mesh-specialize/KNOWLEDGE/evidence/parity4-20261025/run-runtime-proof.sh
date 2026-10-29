#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "${1:?usage: bash run-runtime-proof.sh ROOT}" && pwd)
OUT=${EVIDENCE_ROOT:?set a new absolute EVIDENCE_ROOT}
[[ $OUT == /* ]]
mkdir "$OUT"
BUNDLE="$ROOT/runtime-score-bundle"
export TMPDIR="$ROOT/tmp/runtime-proof" CUDA_CACHE_PATH="$ROOT/tmp/runtime-proof/cuda"
export XDG_CACHE_HOME="$ROOT/tmp/runtime-proof/cache"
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
    for graph in off auto; do
        export MESH_SPECIALIZE_DECODE_GRAPH="$graph" MESH_SPECIALIZE_VERIFY_GRAPH="$graph"
        jq -n --arg kv "$kv" --arg graph "$graph" '[{prompt_tokens:9,chunk_rows:2048,
            capacity:40960,output_tokens:2,path:"fresh",depth:1,graph:$graph,kv:$kv,
            failure:"none",stop_tokens:[]}]' > "$OUT/$kv-$graph-cases.json"
        printf 'RUNTIME_PROOF_START kv=%s graph=%s\n' "$kv" "$graph"
        MESH_SPECIALIZE_BOUNDARY_PREFIX=on MESH_SPECIALIZE_BOUNDARY_EXECUTOR=on \
            timeout --kill-after=15s 1800 "$BUNDLE/xtask" specialize qwen-prefill-boundary-check \
            --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
            --tokens "@$ROOT/inputs/pg19-8k.txt" --ptx "$BUNDLE/probes.ptx" --device 0 \
            --cases "$OUT/$kv-$graph-cases.json" --output "$OUT/$kv-$graph" > "$OUT/$kv-$graph.log" 2>&1
        jq -e '.all_passed == true and .prefix.all_passed == true and .executor.all_passed == true and
            .prefix.cache_hits==3 and .prefix.evicted_before_continuation == true and
            (.prefix.suffixes|length)==2 and .executor.actual_forward_calls==9' "$OUT/$kv-$graph/case-0000.json" >/dev/null
        printf 'RUNTIME_PROOF_PASS kv=%s graph=%s\n' "$kv" "$graph"
    done
done
for kv in bf16 fp8; do
    export MESH_SPECIALIZE_KV_DTYPE="$kv"
    unset MESH_SPECIALIZE_DECODE_GRAPH MESH_SPECIALIZE_VERIFY_GRAPH
    for pass in 0 1; do
        printf 'MODEL_SAMPLING_START kv=%s pass=%s\n' "$kv" "$pass"
        MESH_SPECIALIZE_SAMPLING='{"temperature":0.8,"top_k":20,"top_p":0.9,"min_p":0.05,"presence_penalty":0.1,"frequency_penalty":0.1,"seed":42}' \
            timeout --kill-after=15s 1800 "$BUNDLE/xtask" specialize qwen-model-bench \
            --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
            --tokens "@$ROOT/inputs/story-128.txt" --output-tokens 16 --repetitions 1 \
            --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/sampling-$kv-$pass.json" --capacity 40960 \
            > "$OUT/sampling-$kv-$pass.log" 2>&1
        jq -e '.completed == true and .execution.sampling.sampled_outputs==16 and
            (.repetitions[0].generated_token_ids|length)==16' "$OUT/sampling-$kv-$pass.json" >/dev/null
    done
    jq -e -s '.[0].repetitions[0].generated_token_ids==.[1].repetitions[0].generated_token_ids' \
        "$OUT/sampling-$kv-0.json" "$OUT/sampling-$kv-1.json" >/dev/null
    printf 'MODEL_SAMPLING_REPLAY_PASS kv=%s\n' "$kv"
done
