#!/usr/bin/env bash
# Existing native-forward fixtures, diagnostic only; no inference policy change.
set -euo pipefail
ROOT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
BUNDLE="$ROOT/captured-stem-bundle"
FIXTURE="$ROOT/inputs/captured-stem-forward-fixture.json"
OUT=/data/parity4-evidence-20261025/captured-stem-pipeline-comparison
mkdir "$OUT"
export TMPDIR="$ROOT/tmp/captured-stem" CUDA_CACHE_PATH="$ROOT/tmp/captured-stem/cuda"
export XDG_CACHE_HOME="$ROOT/tmp/captured-stem/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
exec 9<>/tmp/mesh-specialize-gpu0.lock
flock -w 172800 9
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
(( free >= 30000 ))
(cd "$BUNDLE" && sha256sum --check SHA256SUMS)
printf '%s  %s\n' c5a18c194df1cde101455a3b0167097962c8c81c76e6502593c79e4044f7806f "$FIXTURE" | sha256sum --check --status
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$FIXTURE" "$0" > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0
for arm in off on; do
    export MESH_SPECIALIZE_FC_PIPELINE_STEM_CHECK="$arm"
    printf 'CAPTURED_STEM_PIPELINE_START arm=%s\n' "$arm"
    timeout --kill-after=30s 1800 "$BUNDLE/xtask" specialize native-mtp-forward-check \
        --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer --fixture "$FIXTURE" \
        --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/$arm.json" > "$OUT/$arm.log" 2>&1
    jq -e '.all_passed==true and .consistency_all_passed==true and
        .native_mtp_admitted==false and .independent_arithmetic_qualified==false and
        .model_executable==false and .timing_claim==false and
        .fixture_sha256=="c5a18c194df1cde101455a3b0167097962c8c81c76e6502593c79e4044f7806f" and
        .stem_diagnostic.all_passed==true and (.stem_diagnostic.cases|length)==4 and
        [.stem_diagnostic.cases[].rows]==[1,1,5,5] and
        [.stem_diagnostic.cases[].fixture]==["frozen_mixed_bf16_v1","actual_normalized_target_hidden",
            "frozen_mixed_bf16_v1","actual_normalized_target_hidden"]' "$OUT/$arm.json" >/dev/null
    printf 'CAPTURED_STEM_PIPELINE_PASS arm=%s\n' "$arm"
done
jq -e 'all(.stem_diagnostic.cases[];has("captured_fc_pipeline")|not)' "$OUT/off.json" >/dev/null
jq -e 'all(.stem_diagnostic.cases[]; . as $stem | .captured_fc_pipeline |
    .all_passed==true and .captured_stem==true and .differential_only==true and
    .input_sha256==$stem.fc_input_sha256 and
    .control_output_sha256==.candidate_output_sha256 and
    .input.original_device_input_unchanged==true and
    .physical_parent.expected_sha256==.physical_parent.initial_resident_sha256 and
    .physical_parent.initial_resident_sha256==.physical_parent.final_resident_sha256 and
    .case.tokens==$stem.rows and .case.runs==16 and .case.exact_mismatches==0 and
    .case.guard_mismatches==0 and .case.nonfinite_outputs==0 and
    .case.input_padding_bytes==0 and .case.immutable_checks_per_run==true and
    .independent_arithmetic_qualified==false and .timing_claim==false and
    .native_mtp_admitted==false and .model_executable==false)' "$OUT/on.json" >/dev/null
jq -e -s 'def stem: .stem_diagnostic.cases|map(del(.captured_fc_pipeline));
    (.[0]|stem)==(.[1]|stem)' "$OUT/off.json" "$OUT/on.json" >/dev/null
sha256sum "$OUT"/*.json "$OUT"/*.log > "$OUT/outputs.sha256"
printf 'CAPTURED_STEM_PIPELINE_COMPLETE captured_rows=1,5 wide_inputs_pending=true no_promotion=true\n'
