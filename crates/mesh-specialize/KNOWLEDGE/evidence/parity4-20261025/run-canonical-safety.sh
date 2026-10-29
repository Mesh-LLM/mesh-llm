#!/usr/bin/env bash
# Explicit standalone canonical operator sanitizer runs, never model qualification.
set -euo pipefail
ROOT=$(cd "${1:?usage: bash run-canonical-safety.sh ROOT BUNDLE COMMAND}" && pwd)
LABEL=${2:?missing bundle label}
COMMAND=${3:?missing standalone command}
[[ $LABEL =~ ^[a-z0-9-]+$ && $COMMAND =~ ^canonical-[a-z0-9-]+-check$ ]]
OUT=${EVIDENCE_ROOT:?set a new absolute EVIDENCE_ROOT}
[[ $OUT == /* ]]
mkdir "$OUT"
BUNDLE="$ROOT/$LABEL"
export TMPDIR="$ROOT/tmp/canonical-safety" CUDA_CACHE_PATH="$ROOT/tmp/canonical-safety/cuda"
export XDG_CACHE_HOME="$ROOT/tmp/canonical-safety/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w "${GPU_LOCK_WAIT:-0}" 9
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
(( free >= 30000 ))
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$0" > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0
for tool in memcheck synccheck racecheck; do
    printf 'CANONICAL_SAFETY_START command=%s tool=%s\n' "$COMMAND" "$tool"
    timeout --kill-after=15s 1200 /usr/local/cuda/bin/compute-sanitizer --tool "$tool" \
        --error-exitcode 3 "$BUNDLE/xtask" specialize "$COMMAND" \
        --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/$tool.json" > "$OUT/$tool.log" 2>&1
    jq -e '.all_passed == true' "$OUT/$tool.json" >/dev/null
    grep -Eq '(ERROR SUMMARY: 0 errors|RACECHECK SUMMARY: 0 hazards)' "$OUT/$tool.log"
    printf 'CANONICAL_SAFETY_PASS command=%s tool=%s\n' "$COMMAND" "$tool"
done
