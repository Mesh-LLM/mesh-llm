#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "${1:?usage: bash run-canonical-shared.sh ROOT}" && pwd)
OUT=${EVIDENCE_ROOT:?set a new absolute EVIDENCE_ROOT}
[[ $OUT == /* ]]
mkdir "$OUT"
BUNDLE=${RUNTIME_BUNDLE:-$ROOT/canonical-shared-bundle}
export TMPDIR="$ROOT/tmp/canonical-shared" CUDA_CACHE_PATH="$ROOT/tmp/canonical-shared/cuda"
export XDG_CACHE_HOME="$ROOT/tmp/canonical-shared/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w "${GPU_LOCK_WAIT:-0}" 9
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
(( free >= 30000 ))
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$0" > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0
printf 'CANONICAL_SHARED_OPERATOR_START\n'
timeout --kill-after=15s 1800 "$BUNDLE/xtask" specialize canonical-fp8-shared-check \
    --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/operator.json" > "$OUT/operator.log" 2>&1
jq -e '.all_passed == true and .case_count==545 and (.timing.cases|length)==20' "$OUT/operator.json" >/dev/null
printf 'CANONICAL_SHARED_OPERATOR_COMPLETE\n'
