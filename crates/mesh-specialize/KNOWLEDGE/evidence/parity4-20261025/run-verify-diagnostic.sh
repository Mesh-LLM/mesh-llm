#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "${1:?usage: run-verify-diagnostic.sh ROOT}" && pwd)
LABEL=${2:-verify-same-state}
CASES=${3:-head-divergence-eager-cases.json}
FROM_ROUND=${4:-0}
THROUGH_ROUND=${5:-18446744073709551615}
BUNDLE_NAME=${6:-bundle}
[[ "$LABEL" =~ ^[a-z0-9-]+$ ]] || exit 2
[[ "$CASES" =~ ^[a-z0-9-]+\.json$ ]] || exit 2
[[ "$FROM_ROUND" =~ ^[0-9]+$ ]] || exit 2
[[ "$THROUGH_ROUND" =~ ^[0-9]+$ ]] || exit 2
[[ "$BUNDLE_NAME" =~ ^[a-z0-9-]+$ ]] || exit 2
BUNDLE="$ROOT/$BUNDLE_NAME"
OUT="$ROOT/$LABEL"
export TMPDIR="$ROOT/tmp" TMP="$ROOT/tmp" TEMP="$ROOT/tmp"
export CUDA_CACHE_PATH="$ROOT/tmp/cuda" XDG_CACHE_HOME="$ROOT/tmp/cache"
export NODE_COMPILE_CACHE="$ROOT/tmp/node" BUN_RUNTIME_TRANSPILER_CACHE_PATH="$ROOT/tmp/bun"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -n 9 || { printf 'VERIFY_DIAG_BUSY_LOCK\n'; exit 2; }
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
if (( free < 30000 )); then
    nvidia-smi -i 0 --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader
    printf 'VERIFY_DIAG_BUSY_GPU free_mib=%s\n' "$free"
    exit 2
fi
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream
export MESH_SPECIALIZE_KV_DTYPE=fp8 MESH_SPECIALIZE_DECODE_GRAPH=off
export MESH_SPECIALIZE_VERIFY_GRAPH=off MESH_SPECIALIZE_STREAM_MAX_ROWS=2048
export MESH_SPECIALIZE_BOUNDARY_VERIFY_DIAGNOSTIC=on
export MESH_SPECIALIZE_BOUNDARY_VERIFY_FROM_ROUND="$FROM_ROUND"
export MESH_SPECIALIZE_BOUNDARY_VERIFY_THROUGH_ROUND="$THROUGH_ROUND"
rc=0
timeout --kill-after=15s 1800 "$BUNDLE/xtask" specialize qwen-prefill-boundary-check \
    --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
    --tokens "@$ROOT/inputs/pg19-8k.txt" --ptx "$BUNDLE/probes.ptx" --device 0 \
    --cases "$ROOT/src/crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/$CASES" \
    --output "$OUT" > "$ROOT/$LABEL.log" 2>&1 || rc=$?
printf 'VERIFY_DIAG_EXIT=%s\n' "$rc"
# Failure remains evidence; do not turn the case's correctness verdict into PASS.
exit "$rc"
