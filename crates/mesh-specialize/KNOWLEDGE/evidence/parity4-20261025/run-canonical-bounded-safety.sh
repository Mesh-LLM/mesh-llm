#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "${1:?usage: bash run-canonical-bounded-safety.sh ROOT}" && pwd)
OUT=${EVIDENCE_ROOT:?set a new absolute EVIDENCE_ROOT}
[[ $OUT == /* ]]
mkdir "$OUT"
BUNDLE="$ROOT/canonical-safety-bundle"
SANITIZER=/usr/local/cuda/bin/compute-sanitizer
export TMPDIR="$ROOT/tmp/canonical-safety" CUDA_CACHE_PATH="$ROOT/tmp/canonical-safety/cuda"
export XDG_CACHE_HOME="$ROOT/tmp/canonical-safety/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w "${GPU_LOCK_WAIT:-0}" 9
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
(( free >= 30000 ))
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$0" "$SANITIZER" > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_CANONICAL_CHECK_SCOPE=safety
failed=0
for operator in canonical-fp8-attention-check canonical-bf16-attention-check canonical-nvfp4-rows-check; do
    for tool in memcheck synccheck racecheck; do
        tag="$operator-$tool"
        printf 'BOUNDED_SAFETY_START operator=%s tool=%s\n' "$operator" "$tool"
        rc=0
        timeout --kill-after=30s 1200 "$SANITIZER" --tool "$tool" --error-exitcode 3 \
            "$BUNDLE/xtask" specialize "$operator" --ptx "$BUNDLE/probes.ptx" --device 0 \
            --output "$OUT/$tag.json" > "$OUT/$tag.log" 2>&1 || rc=$?
        summary=false
        if [[ $rc == 0 ]] && jq -e '.all_passed==true and .scope=="bounded sanitizer cases; not full operator coverage"' \
            "$OUT/$tag.json" >/dev/null 2>&1; then
            if [[ $tool == racecheck ]]; then
                if grep -Eq 'ERROR SUMMARY: 0 errors|RACECHECK SUMMARY: 0 hazards' "$OUT/$tag.log"; then summary=true; fi
            elif grep -Eq 'ERROR SUMMARY: 0 errors' "$OUT/$tag.log"; then summary=true; fi
        fi
        jq -nc --arg operator "$operator" --arg tool "$tool" --argjson rc "$rc" --argjson passed "$summary" \
            '{operator:$operator,tool:$tool,exit_code:$rc,passed:$passed,scope:"bounded standalone sanitizer only"}' >> "$OUT/rows.jsonl"
        if [[ $summary != true ]]; then failed=1; fi
        printf 'BOUNDED_SAFETY_RESULT operator=%s tool=%s exit=%s passed=%s\n' "$operator" "$tool" "$rc" "$summary"
    done
done
jq -s '{scope:"bounded standalone sanitizer only",complete:(length==9 and all(.passed==true)),rows:.}' \
    "$OUT/rows.jsonl" > "$OUT/summary.json"
exit "$failed"
