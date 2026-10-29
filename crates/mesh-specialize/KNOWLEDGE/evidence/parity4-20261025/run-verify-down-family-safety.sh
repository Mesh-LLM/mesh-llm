#!/usr/bin/env bash
# Projection-only strict safety; full numerical cases, no timing or policy change.
set -euo pipefail
ROOT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
BUNDLE="$ROOT/down-family-bundle"
OUT=/data/parity4-evidence-20261025/verify-down-family-strict-safety
mkdir "$OUT"
export TMPDIR="$ROOT/tmp/down-family-safety" CUDA_CACHE_PATH="$ROOT/tmp/down-family-safety/cuda"
export XDG_CACHE_HOME="$ROOT/tmp/down-family-safety/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
exec 9<>/tmp/mesh-specialize-gpu0.lock
flock -w 172800 9
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
(( free >= 30000 ))
printf '%s  %s\n' 23715821cac527960909e1dacc8d13d28c8e0c7e8183a1c7f9d85affab9e5316 "$BUNDLE/xtask" | sha256sum --check --status
printf '%s  %s\n' 2b62c6d84576aae946d1f6d6073a8ff379b1bcf91071328230035eccf0046a83 "$BUNDLE/probes.ptx" | sha256sum --check --status
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$0" > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_CANONICAL_CHECK_SCOPE=safety
for tool in memcheck synccheck racecheck; do
    printf 'VERIFY_DOWN_SAFETY_START tool=%s\n' "$tool"
    timeout --kill-after=30s 1800 /usr/local/cuda/bin/compute-sanitizer --tool "$tool" \
        --error-exitcode 3 "$BUNDLE/xtask" specialize verify-fp8-down-family-check \
        --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/$tool.json" > "$OUT/$tool.log" 2>&1
    jq -e '.kind=="verify-fp8-down-family-comparison-v1" and .all_passed==true and
        .defaults_changed==false and .safety_scope==true and (.cases|length)==3 and
        [.cases[].tokens]==[2,3,4] and all(.cases[];.all_passed==true and
            .n==5120 and .k==17408 and .timing==null and (.comparisons|length)==2 and
            all(.comparisons[];.guards_intact==true and
                .all_outputs_finite_repeatable_rne==true and .worst_error_over_bound<=1))' \
        "$OUT/$tool.json" >/dev/null
    if [[ $tool == racecheck ]]; then
        grep -Eq 'RACECHECK SUMMARY: 0 hazards displayed \(0 errors, 0 warnings\)' "$OUT/$tool.log"
    else
        grep -Eq 'ERROR SUMMARY: 0 errors' "$OUT/$tool.log"
    fi
    if grep -Eq '(ERROR SUMMARY: [1-9]|RACECHECK SUMMARY: [1-9]|[1-9][0-9,]* warnings\))' "$OUT/$tool.log"; then exit 1; fi
    printf 'VERIFY_DOWN_SAFETY_PASS tool=%s\n' "$tool"
done
sha256sum "$OUT"/*.json "$OUT"/*.log > "$OUT/outputs.sha256"
printf 'VERIFY_DOWN_SAFETY_COMPLETE model_quality_pending=true no_promotion=true\n'
