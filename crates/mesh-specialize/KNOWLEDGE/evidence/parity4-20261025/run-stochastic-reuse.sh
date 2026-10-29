#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "${1:?usage: bash run-stochastic-reuse.sh ROOT}" && pwd)
OUT=${EVIDENCE_ROOT:?set a new absolute EVIDENCE_ROOT}
[[ $OUT == /* ]]
mkdir "$OUT"
BUNDLE="$ROOT/nvfp4-shared-bundle"
export TMPDIR="$ROOT/tmp/stochastic-reuse" CUDA_CACHE_PATH="$ROOT/tmp/stochastic-reuse/cuda"
export XDG_CACHE_HOME="$ROOT/tmp/stochastic-reuse/cache"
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
        for arm in off on; do
            printf 'STOCHASTIC_REUSE_START kv=%s depth=%s arm=%s\n' "$kv" "$depth" "$arm"
            MESH_SPECIALIZE_STOCHASTIC_REUSE="$arm" MESH_SPECIALIZE_SPECULATION="mtp$depth" \
                timeout --kill-after=30s 3600 "$BUNDLE/xtask" specialize qwen-model-bench \
                --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
                --tokens "@$ROOT/inputs/story-128.txt" --output-tokens 32 --repetitions 2 \
                --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/$kv-$depth-$arm.json" --capacity 40960 \
                > "$OUT/$kv-$depth-$arm.log" 2>&1
        done
        jq -e -s '.[0] as $off|.[1] as $on|
            all(.[];.completed==true and .gpu_greedy==false) and
            all(range(0;2);. as $i|
                $off.repetitions[$i].generated_token_ids==$on.repetitions[$i].generated_token_ids and
                $off.repetitions[$i].stochastic.rounds==$on.repetitions[$i].stochastic.rounds and
                $on.repetitions[$i].stochastic.counts.rebuilds==1 and
                $on.repetitions[$i].stochastic.counts.reused_draft_rounds>0 and
                $on.repetitions[$i].stochastic.counts.teacher_rows>0 and
                $on.repetitions[$i].stochastic.counts.draft_rows<$off.repetitions[$i].stochastic.counts.draft_rows) and
            $on.repetitions[0].generated_token_ids==$on.repetitions[1].generated_token_ids' \
            "$OUT/$kv-$depth-off.json" "$OUT/$kv-$depth-on.json" >/dev/null
        printf 'STOCHASTIC_REUSE_IDENTITY_PASS kv=%s depth=%s\n' "$kv" "$depth"
    done
done
