#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "${1:?usage: bash run-fc-vector.sh ROOT}" && pwd)
OUT=${EVIDENCE_ROOT:?set a new absolute EVIDENCE_ROOT}
[[ $OUT == /* ]]
mkdir "$OUT"
BUNDLE=${RUNTIME_BUNDLE:-$ROOT/fc-vector-bundle}
export TMPDIR="$ROOT/tmp/fc-vector" CUDA_CACHE_PATH="$ROOT/tmp/fc-vector/cuda"
export XDG_CACHE_HOME="$ROOT/tmp/fc-vector/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w "${GPU_LOCK_WAIT:-0}" 9
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
(( free >= 30000 ))
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$0" > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0
printf 'FC_VECTOR_OPERATOR_START\n'
timeout --kill-after=30s 1800 "$BUNDLE/xtask" specialize native-mtp-q8-fc-vector-check \
    --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/operator.json" > "$OUT/operator.log" 2>&1
jq -e '.all_passed==true and .candidate=="native_mtp_q8_fc_vector_k64" and
    (.cases|length)==5 and all(.cases[];.all_passed==true) and
    .kernel_resources.max_threads_per_block>=256' "$OUT/operator.json" >/dev/null
printf 'FC_VECTOR_OPERATOR_PASS\n'
