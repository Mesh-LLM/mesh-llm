#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "${1:?usage: run-gdn-fusion-diagnostic.sh ROOT}" && pwd)
LABEL=${2:-verify-fused-gdn-on}
CASES=${3:-head-divergence-eager-cases.json}
[[ "$LABEL" =~ ^[a-z0-9-]+$ && "$CASES" =~ ^[a-z0-9-]+\.json$ ]] || exit 2
export TMPDIR="$ROOT/tmp" TMP="$ROOT/tmp" TEMP="$ROOT/tmp"
export CUDA_CACHE_PATH="$ROOT/tmp/cuda" XDG_CACHE_HOME="$ROOT/tmp/cache"
export NODE_COMPILE_CACHE="$ROOT/tmp/node" BUN_RUNTIME_TRANSPILER_CACHE_PATH="$ROOT/tmp/bun"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -n 9 || { printf 'GDN_FUSION_BUSY_LOCK\n'; exit 2; }
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
if (( free < 30000 )); then
    nvidia-smi -i 0 --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader
    printf 'GDN_FUSION_BUSY_GPU free_mib=%s\n' "$free"
    exit 2
fi
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream
export MESH_SPECIALIZE_KV_DTYPE=fp8 MESH_SPECIALIZE_DECODE_GRAPH=off
export MESH_SPECIALIZE_VERIFY_GRAPH=off MESH_SPECIALIZE_STREAM_MAX_ROWS=2048
export MESH_SPECIALIZE_VERIFY_FUSED_GDN=on
rc=0
timeout --kill-after=15s 1800 "$ROOT/bundle/xtask" specialize qwen-prefill-boundary-check \
    --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
    --tokens "@$ROOT/inputs/pg19-8k.txt" --ptx "$ROOT/bundle/probes.ptx" --device 0 \
    --cases "$ROOT/src/crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/$CASES" \
    --output "$ROOT/$LABEL" > "$ROOT/$LABEL.log" 2>&1 || rc=$?
printf 'GDN_FUSION_DIAG_EXIT=%s\n' "$rc"
printf 'GDN_FUSION_DIAGNOSTIC_COMPLETE verdict_exit=%s\n' "$rc"
# The caller retains the failed qualification verdict; diagnostics continue.
if (( rc != 0 && rc != 1 )); then exit "$rc"; fi
