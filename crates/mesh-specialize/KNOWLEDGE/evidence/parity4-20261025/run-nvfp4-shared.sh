#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "${1:?usage: bash run-nvfp4-shared.sh ROOT}" && pwd)
OUT=${EVIDENCE_ROOT:?set a new absolute EVIDENCE_ROOT}
[[ $OUT == /* ]]
mkdir "$OUT"
BUNDLE="$ROOT/nvfp4-shared-guards-bundle"
export TMPDIR="$ROOT/tmp/nvfp4-shared" CUDA_CACHE_PATH="$ROOT/tmp/nvfp4-shared/cuda"
export XDG_CACHE_HOME="$ROOT/tmp/nvfp4-shared/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w "${GPU_LOCK_WAIT:-0}" 9
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
(( free >= 30000 ))
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$0" > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0
printf 'NVFP4_SHARED_OPERATOR_START\n'
timeout --kill-after=30s 1800 "$BUNDLE/xtask" specialize nvfp4-down-shared-check \
    --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/operator.json" > "$OUT/operator.log" 2>&1
jq -e '.all_passed==true and .case_count==75 and (.resources|length)==5 and
    all(.cases[];.all_passed==true) and (.timings|length)==5' "$OUT/operator.json" >/dev/null
printf 'NVFP4_SHARED_OPERATOR_PASS\n'
