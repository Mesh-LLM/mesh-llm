#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "${1:?usage: run-storage-proof.sh ROOT EVIDENCE_ROOT}" && pwd)
EVIDENCE=$(cd "${2:?owned evidence root is required}" && pwd)
LABEL=${3:-storage-proof}
BUNDLE_NAME=${4:-storage-bundle}
[[ "$LABEL" =~ ^[a-z0-9-]+$ && "$BUNDLE_NAME" =~ ^[a-z0-9-]+$ ]] || exit 2
OUT="$EVIDENCE/$LABEL"
BUNDLE="$ROOT/$BUNDLE_NAME"
export TMPDIR="$ROOT/tmp" TMP="$ROOT/tmp" TEMP="$ROOT/tmp"
export CUDA_CACHE_PATH="$ROOT/tmp/cuda" XDG_CACHE_HOME="$ROOT/tmp/cache"
export NODE_COMPILE_CACHE="$ROOT/tmp/node" BUN_RUNTIME_TRANSPILER_CACHE_PATH="$ROOT/tmp/bun"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -n 9 || { printf 'STORAGE_BUSY_LOCK\n'; exit 2; }
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
if (( free < 30000 )); then
    nvidia-smi -i 0 --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader
    exit 2
fi
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream
export MESH_SPECIALIZE_KV_DTYPE=fp8 MESH_SPECIALIZE_DECODE_GRAPH=auto
export MESH_SPECIALIZE_STREAM_MAX_ROWS=2048
timeout --kill-after=15s 1800 "$BUNDLE/xtask" specialize qwen-prefill-boundary-check \
    --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
    --tokens "@$ROOT/inputs/pg19-8k.txt" --ptx "$BUNDLE/probes.ptx" --device 0 \
    --cases "$ROOT/src/crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/head-smoke-cases.json" \
    --output "$OUT" > "$EVIDENCE/$LABEL.log" 2>&1
jq -e '.all_passed == true and .cases == 2' "$OUT/summary.json" >/dev/null
oversized=$(find "$OUT" -type f -size +999999c -print -quit)
[[ -z "$oversized" ]] || { printf 'STORAGE_OVERSIZED %s\n' "$oversized"; exit 1; }
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" > "$EVIDENCE/$LABEL-inputs.sha256"
du -sk "$OUT" > "$EVIDENCE/$LABEL-size.txt"
printf 'STORAGE_PROOF_COMPLETE\n'
