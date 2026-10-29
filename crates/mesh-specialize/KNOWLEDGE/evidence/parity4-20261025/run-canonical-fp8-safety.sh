#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "${1:?usage: bash run-canonical-fp8-safety.sh ROOT}" && pwd)
OUT=${EVIDENCE_ROOT:?set a new absolute EVIDENCE_ROOT}
[[ $OUT == /* ]]
mkdir "$OUT"
BUNDLE="$ROOT/canonical-fp8-bundle"
export TMPDIR="$ROOT/tmp/canonical-fp8-safety" CUDA_CACHE_PATH="$ROOT/tmp/canonical-fp8-safety/cuda"
export XDG_CACHE_HOME="$ROOT/tmp/canonical-fp8-safety/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -n 9
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
(( free >= 30000 ))
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$0" > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0
for tool in memcheck synccheck racecheck; do
    printf 'CANONICAL_FP8_SAFETY_START tool=%s\n' "$tool"
    timeout --kill-after=15s 900 /usr/local/cuda/bin/compute-sanitizer --tool "$tool" \
        --error-exitcode 3 "$BUNDLE/xtask" specialize canonical-fp8-rows-check \
        --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/$tool.json" > "$OUT/$tool.log" 2>&1
    jq -e '.all_passed == true and .case_count == 535' "$OUT/$tool.json" >/dev/null
    grep -Eq '(ERROR SUMMARY: 0 errors|RACECHECK SUMMARY: 0 hazards)' "$OUT/$tool.log"
    printf 'CANONICAL_FP8_SAFETY_PASS tool=%s\n' "$tool"
done
