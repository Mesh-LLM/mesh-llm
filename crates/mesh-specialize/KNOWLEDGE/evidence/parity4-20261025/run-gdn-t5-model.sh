#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "${1:?usage: run-gdn-t5-model.sh ROOT}" && pwd)
OUT="$ROOT/gdn-t5-model"
BUNDLE="$ROOT/gdn-t5-bundle"
export TMPDIR="$ROOT/tmp" TMP="$ROOT/tmp" TEMP="$ROOT/tmp"
export CUDA_CACHE_PATH="$ROOT/tmp/cuda" XDG_CACHE_HOME="$ROOT/tmp/cache"
export NODE_COMPILE_CACHE="$ROOT/tmp/node" BUN_RUNTIME_TRANSPILER_CACHE_PATH="$ROOT/tmp/bun"
mkdir "$OUT"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -n 9 || { printf 'T5_MODEL_BUSY_LOCK\n'; exit 2; }
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
if (( free < 30000 )); then
    nvidia-smi -i 0 --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader
    exit 2
fi
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream
export MESH_SPECIALIZE_KV_DTYPE=fp8 MESH_SPECIALIZE_SPECULATION=mtp4
export MESH_SPECIALIZE_BENCH_TIMING=raw-ids-v2 MESH_SPECIALIZE_STREAM_MAX_ROWS=2048
for pair in 0 1; do
    order='legacy ninfer-t16'
    if (( pair % 2 == 1 )); then order='ninfer-t16 legacy'; fi
    for projection in $order; do
        printf 'T5_MODEL_START pair=%s projection=%s\n' "$pair" "$projection"
        MESH_SPECIALIZE_VERIFY_GDN_PROJECTION="$projection" timeout --kill-after=15s 900 \
            "$BUNDLE/xtask" specialize qwen-model-bench \
            --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
            --tokens "@$ROOT/inputs/pg19-8k.txt" --output-tokens 256 --repetitions 1 \
            --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/$pair-$projection.json" \
            --capacity 40960 > "$OUT/$pair-$projection.log" 2>&1
        jq -e '.completed == true and (.repetitions[0].generated_token_ids | length) == 256' \
            "$OUT/$pair-$projection.json" >/dev/null
        if [[ "$projection" == ninfer-t16 ]]; then
            jq -e '.execution.stream_forward.verify_schedule.gdn_projection |
                .requested == "ninfer-t16" and .actual_enqueues > 0 and .dynamic_shared_bytes == 86016' \
                "$OUT/$pair-$projection.json" >/dev/null
        fi
    done
done
printf 'GDN_T5_MODEL_COMPLETE\n'
