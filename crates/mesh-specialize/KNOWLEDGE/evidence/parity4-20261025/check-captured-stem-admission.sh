#!/usr/bin/env bash
# CPU-only synthetic receipt mutations, never device or model qualification.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=$(mktemp -d "${TMPDIR:-/tmp}/captured-stem-admission.XXXXXXXX")
trap 'rm -rf "$WORK"' EXIT
jq -n '
    ("1"*64) as $input | ("2"*64) as $output | ("3"*64) as $parent |
    {all_passed:true,consistency_all_passed:true,native_mtp_admitted:false,
     independent_arithmetic_qualified:false,model_executable:false,timing_claim:false,
     fixture_sha256:"c5a18c194df1cde101455a3b0167097962c8c81c76e6502593c79e4044f7806f",
     stem_diagnostic:{all_passed:true,cases:[range(0;4)|. as $i|
        {rows:(if $i<2 then 1 else 5 end),passed:true,fc_input_sha256:$input,
         fixture:(if ($i%2)==0 then "frozen_mixed_bf16_v1" else "actual_normalized_target_hidden" end)}]}}
    as $off | [$off,($off|.stem_diagnostic.cases|=map(. as $stem|
        .captured_fc_pipeline={kind:"native-mtp-q8-fc-c8-pipeline-captured-stem-v1",
            all_passed:true,captured_stem:true,differential_only:true,
            control:"native_mtp_q8_sliced_k_fc_c8",candidate:"native_mtp_q8_sliced_k_fc_c8_pipeline",
            shape:[5120,10240],block:[256,1,1],dynamic_shared_bytes:0,
            input_sha256:$input,control_output_sha256:$output,candidate_output_sha256:$output,
            input:{sha256:$input,bytes:($stem.rows*10240*2),captured_stem:true,
                original_device_input_unchanged:true},
            physical_parent:{expected_sha256:$parent,initial_resident_sha256:$parent,
                final_resident_sha256:$parent,bytes:55705600,identity_row_map:true,saved_view_matches:true},
            case:{input_sha256:$input,control_output_sha256:$output,tokens:$stem.rows,runs:16,
                live_words_per_run:($stem.rows*5120),grid:[320,1,1],excess_grid:[320,2,1],
                block:[256,1,1],dynamic_shared_bytes:0,exact_mismatches:0,guard_mismatches:0,
                nonfinite_outputs:0,guard_words_per_run:256,input_padding_bytes:0,immutable_checks_per_run:true},
            independent_arithmetic_qualified:false,timing_claim:false,native_mtp_admitted:false,model_executable:false}))]
    | .[]' > "$WORK/positive.json"
jq -e -s -f "$HERE/captured-stem-admission.jq" "$WORK/positive.json" >/dev/null
printf 'CAPTURED_STEM_ADMISSION_POSITIVE_PASS\n'
mutations=(
    'del(.[1].stem_diagnostic.cases[0].captured_fc_pipeline.control_output_sha256,.[1].stem_diagnostic.cases[0].captured_fc_pipeline.candidate_output_sha256)'
    '.[1].stem_diagnostic.cases[0].captured_fc_pipeline.physical_parent |= (.expected_sha256=null|.initial_resident_sha256=null|.final_resident_sha256=null)'
    '.[1].stem_diagnostic.cases[0].captured_fc_pipeline.input_sha256="abc"'
    '.[1].stem_diagnostic.cases|=.[0:3]'
    '.[1].stem_diagnostic.cases[1].fixture="frozen_mixed_bf16_v1"'
    '.[1].stem_diagnostic.cases[0].captured_fc_pipeline.case.runs=15'
    '.[1].stem_diagnostic.cases[0].captured_fc_pipeline.case.guard_mismatches=1'
    '.[1].stem_diagnostic.cases[0].captured_fc_pipeline.case.live_words_per_run=1'
    '.[1].stem_diagnostic.cases[0].captured_fc_pipeline.input.original_device_input_unchanged=false'
    '.[1].stem_diagnostic.cases[0].captured_fc_pipeline.independent_arithmetic_qualified=true'
    '.[0].stem_diagnostic.cases[0].captured_fc_pipeline={}'
)
for i in "${!mutations[@]}"; do
    jq -s "${mutations[$i]} | .[]" "$WORK/positive.json" > "$WORK/mutated.json"
    rc=0
    jq -e -s -f "$HERE/captured-stem-admission.jq" "$WORK/mutated.json" > /dev/null || rc=$?
    [[ $rc == 1 ]]
    printf 'CAPTURED_STEM_ADMISSION_MUTATION_REJECTED index=%s\n' "$i"
done
printf 'CAPTURED_STEM_ADMISSION_COMPLETE positive=1 rejected=11 gpu_executed=false\n'
