#!/usr/bin/env bash
# One completed operator racecheck is bounded evidence, not model-stack safety.
set -euo pipefail
ROOT=$(cd "${1:?usage: bash run-racecheck-row.sh ROOT}" && pwd)
OUT=${EVIDENCE_ROOT:?set a new absolute EVIDENCE_ROOT}
[[ $OUT == /* ]]
mkdir "$OUT"
BUNDLE="$ROOT/storage-compact-bundle"
export TMPDIR="$ROOT/tmp/racecheck-row" CUDA_CACHE_PATH="$ROOT/tmp/racecheck-row/cuda"
export XDG_CACHE_HOME="$ROOT/tmp/racecheck-row/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -n 9
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
(( free >= 30000 ))
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$0" > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0
printf 'RACE_OPERATOR_START\n'
timeout --kill-after=15s 900 /usr/local/cuda/bin/compute-sanitizer --tool racecheck \
    --error-exitcode 3 "$BUNDLE/xtask" specialize prefill-residual-norm-check \
    --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/operator.json" \
    > "$OUT/racecheck.log" 2>&1
jq -e '.all_passed == true' "$OUT/operator.json" >/dev/null
grep -Eq '(RACECHECK SUMMARY: 0 hazards|ERROR SUMMARY: 0 errors)' "$OUT/racecheck.log"
printf 'RACE_OPERATOR_COMPLETE\n'
