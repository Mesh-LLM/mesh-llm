#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "${1:?usage: run-gdn-window-model.sh ROOT}" && pwd)
OUT="$ROOT/gdn-window-model"
BUNDLE="$ROOT/gdn-window-bundle"
export TMPDIR="$ROOT/tmp" TMP="$ROOT/tmp" TEMP="$ROOT/tmp"
export CUDA_CACHE_PATH="$ROOT/tmp/cuda" XDG_CACHE_HOME="$ROOT/tmp/cache"
export NODE_COMPILE_CACHE="$ROOT/tmp/node" BUN_RUNTIME_TRANSPILER_CACHE_PATH="$ROOT/tmp/bun"
mkdir "$OUT"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -n 9 || { printf 'GDN_MODEL_BUSY_LOCK\n'; exit 2; }
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
if (( free < 30000 )); then
    nvidia-smi -i 0 --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader
    printf 'GDN_MODEL_BUSY_GPU free_mib=%s\n' "$free"
    exit 2
fi
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
docker ps --format '{{.Names}} {{.Status}}' > "$OUT/containers-before.txt"
trap 'docker ps --format "{{.Names}} {{.Status}}" > "$OUT/containers-after.txt"' EXIT
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$ROOT/inputs/pg19-8k.txt" > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream
export MESH_SPECIALIZE_KV_DTYPE=fp8 MESH_SPECIALIZE_SPECULATION=mtp1
export MESH_SPECIALIZE_BENCH_TIMING=raw-ids-v2 MESH_SPECIALIZE_STREAM_MAX_ROWS=2048
for pair in 0 1; do
    order='rounded fp32-window'
    if (( pair % 2 == 1 )); then order='fp32-window rounded'; fi
    for arithmetic in $order; do
        printf 'GDN_MODEL_START pair=%s arithmetic=%s\n' "$pair" "$arithmetic"
        MESH_SPECIALIZE_VERIFY_GDN_CONV_ARITHMETIC="$arithmetic" timeout --kill-after=15s 900 \
            "$BUNDLE/xtask" specialize qwen-model-bench \
            --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
            --tokens "@$ROOT/inputs/pg19-8k.txt" --output-tokens 16 --repetitions 1 \
            --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/$pair-$arithmetic.json" \
            --capacity 40960 > "$OUT/$pair-$arithmetic.log" 2>&1
        jq -e '.completed == true and (.repetitions[0].generated_token_ids | length) == 16' \
            "$OUT/$pair-$arithmetic.json" >/dev/null
        if [[ "$arithmetic" == fp32-window ]]; then
            jq -e '.execution.stream_forward.verify_gdn_conv_arithmetic |
                .requested == "fp32-window" and .applied_rows_2 > 0' \
                "$OUT/$pair-$arithmetic.json" >/dev/null
        fi
    done
done
printf 'GDN_WINDOW_MODEL_COMPLETE\n'
