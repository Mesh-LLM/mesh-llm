#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "${1:?usage: run-failures.sh ROOT}" && pwd)
OUT="$ROOT/failure-smoke"
export TMPDIR="$ROOT/tmp" TMP="$ROOT/tmp" TEMP="$ROOT/tmp"
export CUDA_CACHE_PATH="$ROOT/tmp/cuda" XDG_CACHE_HOME="$ROOT/tmp/cache"
export NODE_COMPILE_CACHE="$ROOT/tmp/node" BUN_RUNTIME_TRANSPILER_CACHE_PATH="$ROOT/tmp/bun"
mkdir "$OUT"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -n 9 || { printf 'FAILURE_BUSY_LOCK\n'; exit 2; }
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
if (( free < 30000 )); then
    nvidia-smi -i 0 --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader
    printf 'FAILURE_BUSY_GPU free_mib=%s\n' "$free"
    exit 2
fi
docker ps --format '{{.Names}} {{.Status}}' > "$OUT/containers-before.txt"
for unit in ninfer-qwen38.service battlecity-comfy.service; do
    printf '%s %s\n' "$unit" "$(systemctl --user is-active "$unit" || true)"
done > "$OUT/services-before.txt"
trap 'docker ps --format "{{.Names}} {{.Status}}" > "$OUT/containers-after.txt";
    for unit in ninfer-qwen38.service battlecity-comfy.service; do
        printf "%s %s\n" "$unit" "$(systemctl --user is-active "$unit" || true)";
    done > "$OUT/services-after.txt"' EXIT
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream
export MESH_SPECIALIZE_KV_DTYPE=fp8 MESH_SPECIALIZE_DECODE_GRAPH=auto
export MESH_SPECIALIZE_STREAM_MAX_ROWS=2048 MESH_SPECIALIZE_MTP_DRAFT_GRAPH=on
sha256sum "$ROOT/bundle/xtask" "$ROOT/bundle/probes.ptx" > "$OUT/binary.sha256"
timeout --kill-after=15s 1800 "$ROOT/bundle/xtask" specialize qwen-prefill-boundary-check \
    --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
    --tokens "@$ROOT/inputs/pg19-8k.txt" --ptx "$ROOT/bundle/probes.ptx" --device 0 \
    --cases "$ROOT/src/crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/head-failure-cases.json" \
    --output "$OUT/head" > "$OUT/head.log" 2>&1
jq -e '.all_passed == true and .cases == 5' "$OUT/head/summary.json" >/dev/null
for receipt in "$OUT/head"/case-*.json; do
    jq -e '.all_passed == true and .run.failure.streams_drained == true and
        .run.failure.live_readers == 0 and .run.failure.retained_owner == false and
        .run.failure.next_request_succeeded == true and
        .skip.failure.streams_drained == true and .skip.failure.live_readers == 0 and
        .skip.failure.retained_owner == false and .skip.failure.next_request_succeeded == true' \
        "$receipt" >/dev/null
done
docker ps --format '{{.Names}} {{.Status}}' > "$OUT/containers-after.txt"
printf 'FAILURE_SMOKE_COMPLETE\n'
