#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "${1:?usage: bash run-canonical-operators.sh ROOT}" && pwd)
OUT=${EVIDENCE_ROOT:?set a new absolute EVIDENCE_ROOT}
[[ $OUT == /* ]]
mkdir "$OUT"
BUNDLE="$ROOT/canonical-operators-bundle"
export TMPDIR="$ROOT/tmp/canonical-operators" CUDA_CACHE_PATH="$ROOT/tmp/canonical-operators/cuda"
export XDG_CACHE_HOME="$ROOT/tmp/canonical-operators/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w "${GPU_LOCK_WAIT:-0}" 9
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
(( free >= 30000 ))
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$0" > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0
for command in canonical-fp8-add-rows-check canonical-nvfp4-rows-check canonical-gdn-conv-check; do
    printf 'CANONICAL_OPERATOR_START command=%s\n' "$command"
    timeout --kill-after=15s 1800 "$BUNDLE/xtask" specialize "$command" \
        --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/$command.json" > "$OUT/$command.log" 2>&1
    jq -e '.all_passed == true' "$OUT/$command.json" >/dev/null
    printf 'CANONICAL_OPERATOR_PASS command=%s\n' "$command"
done
