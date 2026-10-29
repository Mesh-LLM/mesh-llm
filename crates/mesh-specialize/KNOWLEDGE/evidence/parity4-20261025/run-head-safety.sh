#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "${1:?usage: run-head-safety.sh ROOT}" && pwd)
OUT="$ROOT/head-safety"
BUNDLE="$ROOT/gdn-window-bundle"
export TMPDIR="$ROOT/tmp" TMP="$ROOT/tmp" TEMP="$ROOT/tmp"
export CUDA_CACHE_PATH="$ROOT/tmp/cuda" XDG_CACHE_HOME="$ROOT/tmp/cache"
export NODE_COMPILE_CACHE="$ROOT/tmp/node" BUN_RUNTIME_TRANSPILER_CACHE_PATH="$ROOT/tmp/bun"
mkdir "$OUT"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -n 9 || { printf 'HEAD_SAFETY_BUSY_LOCK\n'; exit 2; }
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
if (( free < 30000 )); then
    nvidia-smi -i 0 --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader
    printf 'HEAD_SAFETY_BUSY_GPU free_mib=%s\n' "$free"
    exit 2
fi
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
docker ps --format '{{.Names}} {{.Status}}' > "$OUT/containers-before.txt"
trap 'docker ps --format "{{.Names}} {{.Status}}" > "$OUT/containers-after.txt"' EXIT
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream
export MESH_SPECIALIZE_KV_DTYPE=fp8 MESH_SPECIALIZE_DECODE_GRAPH=auto
export MESH_SPECIALIZE_STREAM_MAX_ROWS=2048
command=("$BUNDLE/xtask" specialize qwen-prefill-boundary-check
    --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
    --tokens "@$ROOT/inputs/pg19-8k.txt" --ptx "$BUNDLE/probes.ptx" --device 0
    --cases "$ROOT/src/crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/head-safety-case.json")
timeout --kill-after=15s 900 "${command[@]}" --output "$OUT/control" > "$OUT/control.log" 2>&1
jq -e '.all_passed == true' "$OUT/control/summary.json" >/dev/null
for tool in memcheck synccheck racecheck; do
    printf 'HEAD_SAFETY_START tool=%s\n' "$tool"
    timeout --kill-after=15s 3600 /usr/local/cuda/bin/compute-sanitizer \
        --tool "$tool" --error-exitcode 3 "${command[@]}" --output "$OUT/$tool" \
        > "$OUT/$tool.log" 2>&1
    jq -e '.all_passed == true' "$OUT/$tool/summary.json" >/dev/null
    printf 'HEAD_SAFETY_DONE tool=%s\n' "$tool"
done
printf 'HEAD_SAFETY_COMPLETE\n'
