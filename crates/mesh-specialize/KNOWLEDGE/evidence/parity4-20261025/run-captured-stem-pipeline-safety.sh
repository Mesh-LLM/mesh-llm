#!/usr/bin/env bash
# Focused candidate safety on actual captured operands, not full-stack safety.
set -euo pipefail
ROOT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
HERE="$ROOT/inputs"
BUNDLE="$ROOT/captured-stem-bundle"
BASE=/data/parity4-evidence-20261025/captured-stem-pipeline-comparison
OUT=/data/parity4-evidence-20261025/captured-stem-pipeline-strict-safety
FIXTURE="$HERE/captured-stem-forward-fixture.json"
SANITIZER=/opt/cuda/bin/compute-sanitizer
# The comparison must have completed before this script may acquire the GPU.
(cd "$BASE" && sha256sum --check outputs.sha256)
jq -e -s -f "$HERE/captured-stem-admission.jq" "$BASE/off.json" "$BASE/on.json" >/dev/null
mkdir "$OUT"
export TMPDIR="$ROOT/tmp/captured-stem-safety" CUDA_CACHE_PATH="$ROOT/tmp/captured-stem-safety/cuda"
export XDG_CACHE_HOME="$ROOT/tmp/captured-stem-safety/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
exec 9<>/tmp/mesh-specialize-gpu0.lock
flock -w 172800 9
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
(( free >= 30000 ))
printf '%s  %s\n' 7c8c1947a84dfd4375f6541d383bfd07ded5941b068baf14e5f09ae27bad9722 "$BUNDLE/xtask" | sha256sum --check --status
printf '%s  %s\n' 2b62c6d84576aae946d1f6d6073a8ff379b1bcf91071328230035eccf0046a83 "$BUNDLE/probes.ptx" | sha256sum --check --status
printf '%s  %s\n' c5a18c194df1cde101455a3b0167097962c8c81c76e6502593c79e4044f7806f "$FIXTURE" | sha256sum --check --status
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$FIXTURE" "$HERE/captured-stem-admission.jq" "$0" > "$OUT/inputs.sha256"
"$SANITIZER" --version > "$OUT/sanitizer-version.txt" 2>&1
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_FC_PIPELINE_STEM_CHECK=on
for tool in memcheck synccheck racecheck; do
    printf 'CAPTURED_STEM_SAFETY_START tool=%s\n' "$tool"
    timeout --kill-after=30s 3600 "$SANITIZER" --tool "$tool" --error-exitcode 3 \
        --kernel-name 'regex=native_mtp_q8_sliced_k_fc_c8_pipeline' \
        "$BUNDLE/xtask" specialize native-mtp-forward-check \
        --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer --fixture "$FIXTURE" \
        --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/$tool.json" > "$OUT/$tool.log" 2>&1
    jq -e -s -f "$HERE/captured-stem-admission.jq" "$BASE/off.json" "$OUT/$tool.json" >/dev/null
    if [[ $tool == racecheck ]]; then
        grep -Eq 'RACECHECK SUMMARY: 0 hazards displayed \(0 errors, 0 warnings\)' "$OUT/$tool.log"
    else
        grep -Eq 'ERROR SUMMARY: 0 errors' "$OUT/$tool.log"
    fi
    if grep -Eq '(ERROR SUMMARY: [1-9]|RACECHECK SUMMARY: [1-9]|[1-9][0-9,]* warnings\))' "$OUT/$tool.log"; then exit 1; fi
    printf 'CAPTURED_STEM_SAFETY_PASS tool=%s\n' "$tool"
done
sha256sum "$OUT"/*.json "$OUT"/*.log > "$OUT/outputs.sha256"
printf 'CAPTURED_STEM_SAFETY_COMPLETE focused_candidate_only=true full_stack_pending=true no_promotion=true\n'
