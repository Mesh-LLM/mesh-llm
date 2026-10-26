# Input: jq -e -s -f captured-stem-admission.jq OFF.json ON.json
# Diagnostic-only admission; never independent arithmetic or model qualification.
def sha256: type=="string" and test("^[0-9a-f]{64}$");
def base:
    .all_passed==true and .consistency_all_passed==true and
    .native_mtp_admitted==false and .independent_arithmetic_qualified==false and
    .model_executable==false and .timing_claim==false and
    .fixture_sha256=="c5a18c194df1cde101455a3b0167097962c8c81c76e6502593c79e4044f7806f" and
    .stem_diagnostic.all_passed==true and (.stem_diagnostic.cases|type)=="array" and
    [.stem_diagnostic.cases[].rows]==[1,1,5,5] and
    [.stem_diagnostic.cases[].fixture]==["frozen_mixed_bf16_v1","actual_normalized_target_hidden",
        "frozen_mixed_bf16_v1","actual_normalized_target_hidden"] and
    all(.stem_diagnostic.cases[];.passed==true and (.fc_input_sha256|sha256));
def captured:
    . as $stem | .captured_fc_pipeline |
    .kind=="native-mtp-q8-fc-c8-pipeline-captured-stem-v1" and
    .all_passed==true and .captured_stem==true and .differential_only==true and
    .control=="native_mtp_q8_sliced_k_fc_c8" and
    .candidate=="native_mtp_q8_sliced_k_fc_c8_pipeline" and
    .shape==[5120,10240] and .block==[256,1,1] and .dynamic_shared_bytes==0 and
    all(.input_sha256,.input.sha256,.control_output_sha256,.candidate_output_sha256,
        .physical_parent.expected_sha256,.physical_parent.initial_resident_sha256,
        .physical_parent.final_resident_sha256,.case.input_sha256,
        .case.control_output_sha256;sha256) and
    .input_sha256==$stem.fc_input_sha256 and .input.sha256==.input_sha256 and
    .case.input_sha256==.input_sha256 and
    .control_output_sha256==.candidate_output_sha256 and
    .case.control_output_sha256==.control_output_sha256 and
    .input.bytes==($stem.rows*10240*2) and .input.captured_stem==true and
    .input.original_device_input_unchanged==true and
    .physical_parent.expected_sha256==.physical_parent.initial_resident_sha256 and
    .physical_parent.initial_resident_sha256==.physical_parent.final_resident_sha256 and
    .physical_parent.bytes==55705600 and .physical_parent.identity_row_map==true and
    .physical_parent.saved_view_matches==true and
    .case.tokens==$stem.rows and .case.runs==16 and
    .case.live_words_per_run==($stem.rows*5120) and
    .case.grid==[320,1,1] and .case.excess_grid==[320,2,1] and
    .case.block==[256,1,1] and .case.dynamic_shared_bytes==0 and
    .case.exact_mismatches==0 and .case.guard_mismatches==0 and
    .case.nonfinite_outputs==0 and .case.guard_words_per_run==256 and
    .case.input_padding_bytes==0 and .case.immutable_checks_per_run==true and
    .independent_arithmetic_qualified==false and .timing_claim==false and
    .native_mtp_admitted==false and .model_executable==false;
length==2 and all(.[];base) and
all(.[0].stem_diagnostic.cases[];has("captured_fc_pipeline")|not) and
all(.[1].stem_diagnostic.cases[];captured) and
(.[0].stem_diagnostic.cases)==(.[1].stem_diagnostic.cases|map(del(.captured_fc_pipeline)))
