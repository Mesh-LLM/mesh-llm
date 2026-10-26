#!/usr/bin/env bash
# One GPU lock and immutable evidence for the inactive exact-current-C8 experiment.
set -euo pipefail
ROOT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
BUNDLE="$ROOT/fc-c8-pipeline-bundle"
OUT=/data/parity4-evidence-20261025/fc-c8-pipeline-operator-safety
SANITIZER=/opt/cuda/bin/compute-sanitizer
mkdir "$OUT"
export TMPDIR="$ROOT/tmp/fc-c8-pipeline" CUDA_CACHE_PATH="$ROOT/tmp/fc-c8-pipeline/cuda"
export XDG_CACHE_HOME="$ROOT/tmp/fc-c8-pipeline/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
exec 9<>/tmp/mesh-specialize-gpu0.lock
flock -w 172800 9
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
(( free >= 30000 ))
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$0" > "$OUT/inputs.sha256"
"$SANITIZER" --version > "$OUT/sanitizer-version.txt" 2>&1
nvidia-smi > "$OUT/device.txt"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0
gate() {
    jq -e --argjson safety "$2" '.all_passed==true and .safety_scope==$safety and
        .control=="native_mtp_q8_sliced_k_fc_c8" and
        .candidate=="native_mtp_q8_sliced_k_fc_c8_pipeline" and
        (.cases|length)==44 and
        ([.cases[].tokens]|unique)==[1,2,4,5,6,7,11,127,128,129,2048] and
        all(.cases[];.all_passed==true and .runs==16 and .exact_mismatches==0 and
            .guard_mismatches==0 and .input_padding_bytes==0) and
        (if $safety then .timing==null else (.timing.pairs|length)==7 and
            all(.timing.pairs[];.exact_outputs==true and .ratio>0) end)' "$1" >/dev/null
}
printf 'FC_C8_PIPELINE_START scope=full\n'
timeout --kill-after=30s 3600 "$BUNDLE/xtask" specialize native-mtp-q8-fc-pipeline-check \
    --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/full.json" > "$OUT/full.log" 2>&1
gate "$OUT/full.json" false
printf 'FC_C8_PIPELINE_PASS scope=full\n'
export MESH_SPECIALIZE_CANONICAL_CHECK_SCOPE=safety
for tool in memcheck synccheck racecheck; do
    printf 'FC_C8_PIPELINE_START scope=%s\n' "$tool"
    timeout --kill-after=30s 7200 "$SANITIZER" --tool "$tool" --error-exitcode 3 \
        --kernel-name 'regex=native_mtp_q8_sliced_k_fc_c8_pipeline' \
        "$BUNDLE/xtask" specialize native-mtp-q8-fc-pipeline-check \
        --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/$tool.json" > "$OUT/$tool.log" 2>&1
    gate "$OUT/$tool.json" true
    if [[ $tool == racecheck ]]; then
        grep -Eq 'RACECHECK SUMMARY: 0 hazards displayed \(0 errors, 0 warnings\)' "$OUT/$tool.log"
    else
        grep -q 'ERROR SUMMARY: 0 errors' "$OUT/$tool.log"
    fi
    if grep -Eq '(ERROR SUMMARY: [1-9]|RACECHECK SUMMARY: [1-9]|[1-9][0-9,]* warnings\))' "$OUT/$tool.log"; then exit 1; fi
    printf 'FC_C8_PIPELINE_PASS scope=%s\n' "$tool"
done
sha256sum "$OUT"/*.json "$OUT"/*.log > "$OUT/outputs.sha256"
printf 'FC_C8_PIPELINE_COMPLETE model_real_weights_quality_pending=true no_promotion=true\n'
