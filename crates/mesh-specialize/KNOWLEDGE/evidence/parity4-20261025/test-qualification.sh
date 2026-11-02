#!/usr/bin/env bash
# Reducer/admission tests only. No GPU command, service probe, build, or cleanup.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/run-qualification.sh"
base=${QUALIFICATION_TEST_EVIDENCE_ROOT:-${TMPDIR:-/tmp}}
mkdir -p "$base"
OUT=$(mktemp -d "$base/script-tests.XXXXXX")
inventory > "$OUT/required-rows.txt"
: > "$OUT/rows.jsonl"
jq -Rn '[inputs]|{all:length,unique:(unique|length),
    boundary:(map(select(startswith("boundary/")))|length),
    eos:(map(select(startswith("eos/")))|length),
    failure:(map(select(startswith("failure/")))|length),
    sanitizer:(map(select(startswith("sanitizer/")))|length),
    quality:(map(select(startswith("quality/")))|length)}' < "$OUT/required-rows.txt" |
    jq -e '.all == 406 and .unique == 406 and .boundary == 224 and .eos == 8 and
        .failure == 20 and .sanitizer == 66 and .quality == 42' >/dev/null
for op in canonical-fp8-rows-check canonical-fp8-add-rows-check \
    canonical-nvfp4-rows-check canonical-gdn-conv-check canonical-fp8-attention-check \
    canonical-bf16-attention-check; do
    grep -Fxq "operator/$op" "$OUT/required-rows.txt"
    for tool in memcheck synccheck racecheck; do
        grep -Fxq "sanitizer/$tool/$op" "$OUT/required-rows.txt"
    done
done
aggregate 0
jq -e '.complete == false and .all_passed == false and (.failed_ids|length)==406 and
    (.unrun_sanitizer_ids|length)==66 and (.unrun_quality_ids|length)==42' "$OUT/qualification.json" >/dev/null

# Literal jq records exercise missing, duplicate, failed report and bad process exit.
printf '{"fixture":true}\n' > "$OUT/reducer-evidence.json"
while read -r id; do record "$id" 0 true "$OUT/reducer-evidence.json"; done < "$OUT/required-rows.txt"
aggregate 0
jq -e '.complete == false and .all_passed == false and .failed_ids == [] and
    .observed_rejection == false and .rejection_witnesses == []' "$OUT/qualification.json" >/dev/null
cp "$OUT/rows.jsonl" "$OUT/no-witness-rows.jsonl"

# Synthetic round/cursor admission fixtures, never native execution evidence.
witness_id=boundary/bf16/off/fresh/1/4
jq -n '[{prompt_tokens:1,chunk_rows:2048,capacity:40960,output_tokens:16,
    path:"fresh",depth:4,graph:"off",kv:"bf16",stop_tokens:[],failure:"none"}]' > "$OUT/witness-case.json"
jq -n --slurpfile e "$OUT/witness-case.json" '
    {ordinary_ids:[range(0;16)],speculative_ids:[range(0;16)],stopped:false,
     discarded_after_stop:0,accepted:[2,4,4,1],rounds:[
       {base:1,proposals:4,accepted:2}, {base:4,proposals:4,accepted:4},
       {base:9,proposals:4,accepted:4}, {base:14,proposals:1,accepted:1}]} |
    .rounds |= (to_entries|map(.key as $i | .value | .observed=[
        {round:$i,phase:"Verify",target:(.base+.proposals+1),draft:.base},
        {round:$i,phase:"Fold",target:(.base+.accepted+1),draft:.base},
        {round:$i,phase:"Teacher",target:(.base+.accepted+1),draft:(.base+.accepted+1)}])) |
    . as $c | {schema:"prefill-boundary-v2",claim:"phase-b-evidence-only",all_passed:true,error:null,
        request:($e[0][0]|del(.prompt_tokens)+{tokens:[8]}),
        run:{failure:null,continuation:$c},skip:{failure:null,continuation:$c}}' > "$OUT/witness-report.json"
# Full acceptance is a valid ordinary continuation, but supplies no rejection.
jq '.run.continuation |= (.accepted=[4,4,4] | .rounds=[range(0;3)|
    {base:(1+5*.),proposals:4,accepted:4}] | .rounds |= (to_entries|map(.key as $i | .value |
    .observed=[{round:$i,phase:"Verify",target:(.base+5),draft:.base},
               {round:$i,phase:"Fold",target:(.base+5),draft:.base},
               {round:$i,phase:"Teacher",target:(.base+5),draft:(.base+5)}]))) |
    .skip.continuation=.run.continuation' "$OUT/witness-report.json" > "$OUT/allaccepted.json"
# Reject only a shortened tail: the first two full-depth rounds accept all.
jq '.run.continuation |= (.accepted=[4,4,1,1] | .rounds=[
    {base:1,proposals:4,accepted:4},{base:6,proposals:4,accepted:4},
    {base:11,proposals:4,accepted:1},{base:13,proposals:2,accepted:1}])' "$OUT/witness-report.json" > "$OUT/tail-work.json"
# Use depth 4, budget 16: two full accepts leave five outputs, so the next
# round has four proposals only if six outputs remain. Correct tail budget is 5.
jq '.run.continuation |= (.accepted=[4,4,1,1] | .rounds=[
    {base:1,proposals:4,accepted:4},{base:6,proposals:4,accepted:4},
    {base:11,proposals:3,accepted:1},{base:13,proposals:1,accepted:1}] |
    .rounds |= (to_entries|map(.key as $i | .value | .observed=[
        {round:$i,phase:"Verify",target:(.base+.proposals+1),draft:.base},
        {round:$i,phase:"Fold",target:(.base+.accepted+1),draft:.base},
        {round:$i,phase:"Teacher",target:(.base+.accepted+1),draft:(.base+.accepted+1)}]))) |
    .request.output_tokens=15 | .run.continuation.ordinary_ids=[range(0;15)] |
    .run.continuation.speculative_ids=[range(0;15)] | .skip.continuation=.run.continuation' \
    "$OUT/tail-work.json" > "$OUT/tailonly.json"
jq '.[0].output_tokens=15' "$OUT/witness-case.json" > "$OUT/tail-case.json"

witness_rows() {
    jq -c --arg id "$witness_id" 'select(.id != $id)' "$OUT/no-witness-rows.jsonl" > "$OUT/rows.jsonl"
    record "$witness_id" "${3:-0}" "${4:-true}" "$1" "$2"
}
for variant in allaccepted tailonly; do
    expected_case="$OUT/witness-case.json"
    [[ $variant != tailonly ]] || expected_case="$OUT/tail-case.json"
    case_passed "$OUT/$variant.json" boundary "$expected_case"
    witness_rows "$OUT/$variant.json" "$expected_case"
    aggregate 0
    jq -e '.complete==false and .all_passed==false and .observed_rejection==false' "$OUT/qualification.json" >/dev/null
done
witness_rows "$OUT/witness-report.json" "$OUT/witness-case.json"
aggregate 0
jq -e '.complete == true and .all_passed == true and .failed_ids == [] and
    .observed_rejection == true and (.rejection_witnesses|length)==1 and
    (.rejection_witnesses[0].expected_case_sha256|length)==64' "$OUT/qualification.json" >/dev/null
cp "$OUT/rows.jsonl" "$OUT/valid-rows.jsonl"
cp "$OUT/qualification.json" "$OUT/valid-witness-qualification.json"
for state in failed nonzero; do
    if [[ $state == failed ]]; then
        witness_rows "$OUT/witness-report.json" "$OUT/witness-case.json" 0 false
    else
        witness_rows "$OUT/witness-report.json" "$OUT/witness-case.json" 7 true
    fi
    aggregate 0
    jq -e '.complete==false and .all_passed==false and .observed_rejection==false' "$OUT/qualification.json" >/dev/null
done
cp "$OUT/valid-rows.jsonl" "$OUT/rows.jsonl"
for file in witness-report witness-case; do
    cp "$OUT/$file.json" "$OUT/$file.original.json"
    printf '\n' >> "$OUT/$file.json"
    aggregate 0
    jq -e '.complete==false and .all_passed==false and .observed_rejection==false' "$OUT/qualification.json" >/dev/null
    cp "$OUT/$file.original.json" "$OUT/$file.json"
done
# Matching hashes alone cannot bypass the checker on each aggregation.
witness_rows "$OUT/allaccepted.json" "$OUT/witness-case.json"
aggregate 0
jq -e '.observed_rejection==false' "$OUT/qualification.json" >/dev/null
cp "$OUT/valid-rows.jsonl" "$OUT/rows.jsonl"
ROW_IDS=$witness_id
aggregate 0
jq -e '.observed_rejection==true and .partial_selection==true and
    .complete==false and .all_passed==false and (.rejection_limitation|length)>0' "$OUT/qualification.json" >/dev/null
cp "$OUT/qualification.json" "$OUT/partial-witness-qualification.json"
ROW_IDS=boundary/fp8/auto/fresh/2049/4
aggregate 0
jq -e '.observed_rejection==false and .partial_selection==true and .complete==false' "$OUT/qualification.json" >/dev/null
unset ROW_IDS

record unknown/extra-scenario 0 true "$OUT/reducer-evidence.json"
aggregate 0
jq -e '.complete==false and .evidence_and_inventory_valid==false' "$OUT/qualification.json" >/dev/null
cp "$OUT/valid-rows.jsonl" "$OUT/rows.jsonl"
jq -c 'if .id=="operator/prefill-small-kernels-check" then .exit_code=3 else . end' \
    "$OUT/valid-rows.jsonl" > "$OUT/rows.jsonl"
aggregate 0
jq -e '.complete==false and .evidence_and_inventory_valid==false' "$OUT/qualification.json" >/dev/null
cp "$OUT/valid-rows.jsonl" "$OUT/rows.jsonl"
cp "$OUT/required-rows.txt" "$OUT/original-inventory.txt"
: > "$OUT/required-rows.txt"
aggregate 0
jq -e '.complete == false and .evidence_and_inventory_valid == false' "$OUT/qualification.json" >/dev/null
cp "$OUT/original-inventory.txt" "$OUT/required-rows.txt"
printf '{"fixture":false}\n' > "$OUT/reducer-evidence.json"
aggregate 0
jq -e '.complete == false and .evidence_and_inventory_valid == false' "$OUT/qualification.json" >/dev/null
printf '{"fixture":true}\n' > "$OUT/reducer-evidence.json"
record operator/prefill-small-kernels-check 0 true "$OUT/reducer-evidence.json"
aggregate 0
jq -e '.complete == false and .all_passed == false and
    .failed_ids == ["operator/prefill-small-kernels-check"]' "$OUT/qualification.json" >/dev/null
jq -c 'select(.id != "operator/prefill-small-kernels-check")' "$OUT/rows.jsonl" > "$OUT/no-duplicate.jsonl"
mv "$OUT/no-duplicate.jsonl" "$OUT/rows.jsonl"
record operator/prefill-small-kernels-check 7 true "$OUT/reducer-evidence.json"
aggregate 0
jq -e '.complete == false and .all_passed == false and
    .failed_ids == ["operator/prefill-small-kernels-check"]' "$OUT/qualification.json" >/dev/null
aggregate 2
jq -e '.complete == false and .all_passed == false and .runner_exit_code == 2' "$OUT/qualification.json" >/dev/null

ROW_IDS=boundary/fp8/auto/fresh/2049/4
selected boundary/fp8/auto/fresh/2049/4
if selected boundary/fp8/auto/fresh/2047/4; then exit 1; fi
phase_selected boundary
if phase_selected quality; then exit 1; fi
unset ROW_IDS

# Optional absent services are recorded, but transport/probe failures stay fatal.
[[ $(service_snapshot_state 4 inactive not-found) == not-found ]]
[[ $(service_snapshot_state 3 inactive loaded) == inactive ]]
[[ $(service_snapshot_state 0 active loaded) == active ]]
if service_snapshot_state 4 inactive loaded; then exit 1; fi
if service_snapshot_state 1 inactive not-found; then exit 1; fi

# Final summaries must match the actual tool and reject contradictory findings.
printf '========= ERROR SUMMARY: 0 errors\n' > "$OUT/memory-clean.log"
sanitizer_passed memcheck "$OUT/memory-clean.log"
sanitizer_passed synccheck "$OUT/memory-clean.log"
if sanitizer_passed racecheck "$OUT/memory-clean.log"; then exit 1; fi
printf '========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)\n' > "$OUT/race-clean.log"
sanitizer_passed racecheck "$OUT/race-clean.log"
for finding in '========= RACECHECK SUMMARY: 1 hazards displayed (0 errors, 1 warnings)' \
    '========= ERROR SUMMARY: 1 errors' '========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 1 warnings)'; do
    printf '%s\n' "$finding" > "$OUT/sanitizer-contradiction.log"
    printf '========= ERROR SUMMARY: 0 errors\n' >> "$OUT/sanitizer-contradiction.log"
    if sanitizer_passed racecheck "$OUT/sanitizer-contradiction.log"; then exit 1; fi
    if sanitizer_passed memcheck "$OUT/sanitizer-contradiction.log"; then exit 1; fi
done
if sanitizer_passed memcheck "$OUT/absent-sanitizer.log"; then exit 1; fi

# Actual generated-ID arrays, not a mocked model, exercise the degeneration reducer.
jq -n '{repetitions:[{generated_token_ids:[range(0;256)]}]}' > "$OUT/generation-control.json"
generation_passed "$OUT/generation-control.json" "$OUT/generation-control.json"
jq -n '{repetitions:[{generated_token_ids:[range(0;256)|. % 8]}]}' > "$OUT/generation-loop.json"
if generation_passed "$OUT/generation-control.json" "$OUT/generation-loop.json"; then exit 1; fi
jq -n '{repetitions:[{generated_token_ids:[range(0;256)|248046]}]}' > "$OUT/generation-special.json"
if generation_passed "$OUT/generation-control.json" "$OUT/generation-special.json"; then exit 1; fi
jq -n '{repetitions:[{generated_token_ids:[]}]}' > "$OUT/generation-empty.json"
if generation_passed "$OUT/generation-control.json" "$OUT/generation-empty.json"; then exit 1; fi

# Reject plausible reports lacking strict ordinary identity or real EOS evidence.
jq -n '[{prompt_tokens:2,chunk_rows:2048,capacity:40960,output_tokens:16,
    path:"fresh",depth:4,graph:"auto",kv:"fp8",stop_tokens:[248046],failure:"none"}]' > "$OUT/case.json"
jq -n --slurpfile case "$OUT/case.json" '{schema:"prefill-boundary-v2",all_passed:true,
    request:($case[0][0]|del(.prompt_tokens)|.tokens=[8,9]),
    run:{continuation:{ordinary_ids:[248046],speculative_ids:[248046],stopped:true,discarded_after_stop:0}},
    skip:{continuation:{ordinary_ids:[248046],speculative_ids:[248046],stopped:true,discarded_after_stop:0}}}' > "$OUT/report.json"
case_passed "$OUT/report.json" first "$OUT/case.json"
if case_passed "$OUT/report.json" midround "$OUT/case.json"; then exit 1; fi
jq '.run.continuation.ordinary_ids=[123]' "$OUT/report.json" > "$OUT/divergent.json"
if case_passed "$OUT/divergent.json" first "$OUT/case.json"; then exit 1; fi
jq '.all_passed=false' "$OUT/report.json" > "$OUT/failed.json"
if case_passed "$OUT/failed.json" first "$OUT/case.json"; then exit 1; fi
if case_passed "$OUT/absent.json" first "$OUT/case.json"; then exit 1; fi
jq '.request.depth=1' "$OUT/report.json" > "$OUT/wrong-case.json"
if case_passed "$OUT/wrong-case.json" first "$OUT/case.json"; then exit 1; fi
jq '.[0].stop_tokens=[]' "$OUT/case.json" > "$OUT/fixed-count-case.json"
jq '.request.stop_tokens=[] |
    .run.continuation={ordinary_ids:[range(0;16)],speculative_ids:[range(0;16)],stopped:false,discarded_after_stop:0} |
    .skip.continuation=.run.continuation' "$OUT/report.json" > "$OUT/fixed-count-report.json"
case_passed "$OUT/fixed-count-report.json" boundary "$OUT/fixed-count-case.json"
for mutation in '.run.continuation.ordinary_ids=[range(0;15)] | .run.continuation.speculative_ids=[range(0;15)]' \
    '.skip.continuation.ordinary_ids=[range(0;17)] | .skip.continuation.speculative_ids=[range(0;17)]' \
    '.run.continuation.stopped=true' '.skip.continuation.discarded_after_stop=1'; do
    jq "$mutation" "$OUT/fixed-count-report.json" > "$OUT/wrong-output-count.json"
    if case_passed "$OUT/wrong-output-count.json" boundary "$OUT/fixed-count-case.json"; then exit 1; fi
done
jq '.run.failure={site:"capacity",streams_drained:true,live_readers:0,retained_owner:false,next_request_succeeded:true} |
    .skip.failure=.run.failure' "$OUT/report.json" > "$OUT/fault.json"
case_passed "$OUT/fault.json" failure "$OUT/case.json"
for mutation in '.run.failure.live_readers=1' '.skip.failure.streams_drained=false' \
    '.run.failure.retained_owner=true' '.skip.failure.next_request_succeeded=false' '.run.failure.site="final_drain"'; do
    jq "$mutation" "$OUT/fault.json" > "$OUT/fault-mutated.json"
    if case_passed "$OUT/fault-mutated.json" failure "$OUT/case.json"; then exit 1; fi
done

for pair in '"none"|"capacity"' '{"forward_at":0}|{"forward":0}' \
    '{"export_at":1}|{"export":1}' '"final_drain"|"final_drain"' \
    '"wrong_extent_reuse"|"wrong_extent_reuse"'; do
    failure=${pair%%|*}; site=${pair#*|}
    jq --argjson failure "$failure" '.[0].failure=$failure' "$OUT/case.json" > "$OUT/site-case.json"
    jq --argjson failure "$failure" --argjson site "$site" \
        '.request.failure=$failure | .run.failure.site=$site | .skip.failure.site=$site' \
        "$OUT/fault.json" > "$OUT/site-report.json"
    case_passed "$OUT/site-report.json" failure "$OUT/site-case.json"
done

# Projected measured counters from the completed 49,148-target FP8 verify run.
# This proves admission behavior only, not a fresh model-quality result.
CONTROL="$here/exact-control-env.json"
printf '{}\n' > "$OUT/candidate-selectors.json"
score_passed "$here/score-dispatch-fixture.json" on fp8 verify 512
if score_passed "$here/score-dispatch-fixture.json" off fp8 decode 512; then exit 1; fi
for mutation in '.stream_forward.fp8_decode_schedule.selected_a16=0' \
    '.stream_forward.verify_schedule.epilogues.down_add.dispatches=0' \
    '.stream_forward.kv_fp8_direct.kv_fp8_verify_v2.dispatch_count=0' \
    '.streams[0].full_logits_sha256=null' '.streams[0].input_tokens_sha256=("0"*64)' \
    '.streams[0].domain="other"' '.score_mode="decode"'; do
    jq "$mutation" "$here/score-dispatch-fixture.json" > "$OUT/dispatch-mutated.json"
    if score_passed "$OUT/dispatch-mutated.json" on fp8 verify 512; then exit 1; fi
done

# Exact-candidate synthetic admission fixtures: counter values are not native evidence.
# BEGIN exact score fixtures
jq -n '{MESH_SPECIALIZE_GDN_CANONICAL_INPUT:"on",MESH_SPECIALIZE_GDN_CANONICAL_OUTPUT:"on",
    MESH_SPECIALIZE_GDN_VERIFY_MLP:"on",MESH_SPECIALIZE_GDN_VERIFY_ATTENTION:"on"}' > "$OUT/candidate-selectors.json"
jq --slurpfile selectors "$OUT/candidate-selectors.json" '
    .environment += $selectors[0] |
    .stream_forward.canonical_target={enabled:false} |
    .stream_forward.gdn_fusion_schedule.canonical_input={
        requested:true,handles_resolved:true,full_canonical_precedence:false,
        qkv_enqueues:1,z_enqueues:1,conv_enqueues:1,recorded_conv_enqueues:0,
        output:{requested:true,handle_resolved:true,enqueues:1},
        verify_mlp:{requested:true,handles_resolved:true,nvfp4_swiglu_enqueues:1,
            nvfp4_down_add_enqueues:1,fp8_gate_enqueues:1,fp8_up_enqueues:1,
            fp8_silu_enqueues:1,fp8_down_add_enqueues:1},
        verify_attention:{requested:true,handles_resolved:true,q_with_gate_enqueues:1,
            k_enqueues:1,v_enqueues:1,output_add_enqueues:1,split_reduce_enqueues:1}} |
    .stream_forward.verify_schedule.selected_fp8_w16s1=0 |
    .stream_forward.verify_schedule.selected_nvfp4_swiglu=0 |
    .stream_forward.verify_schedule.epilogues.down_add.dispatches=0 |
    .stream_forward.verify_schedule.epilogues.down_v2.dispatches=0 |
    .stream_forward.verify_schedule.epilogues.fp8_swiglu.dispatches=0 |
    .stream_forward.verify_schedule.fp8_pair.launches=0 |
    .stream_forward.kv_fp8_direct.kv_fp8_verify_v2.dispatch_count=0' \
    "$here/score-dispatch-fixture.json" > "$OUT/exact-score.json"
score_passed "$OUT/exact-score.json" on fp8 verify 512
# Baseline MLP/attention counters can be absent for this explicit profile, never for legacy.
jq '.stream_forward.kv_dtype="bf16"' "$OUT/exact-score.json" > "$OUT/exact-bf16.json"
score_passed "$OUT/exact-bf16.json" on bf16 verify 512
fields=(qkv_enqueues z_enqueues conv_enqueues output.enqueues
    verify_mlp.nvfp4_swiglu_enqueues verify_mlp.nvfp4_down_add_enqueues
    verify_mlp.fp8_gate_enqueues verify_mlp.fp8_up_enqueues verify_mlp.fp8_silu_enqueues
    verify_mlp.fp8_down_add_enqueues verify_attention.q_with_gate_enqueues
    verify_attention.k_enqueues verify_attention.v_enqueues
    verify_attention.output_add_enqueues verify_attention.split_reduce_enqueues)
for field in "${fields[@]}"; do
    for mode in zero missing wrongpath; do
        jq --arg path "$field" --arg mode "$mode" '
            (["stream_forward","gdn_fusion_schedule","canonical_input"] + ($path|split("."))) as $p |
            if $mode == "zero" then setpath($p;0)
            elif $mode == "missing" then delpaths([$p])
            else getpath($p) as $v | setpath(["wrong_execution"]+$p;$v) | delpaths([$p]) end' \
            "$OUT/exact-score.json" > "$OUT/dispatch-mutated.json"
        if score_passed "$OUT/dispatch-mutated.json" on fp8 verify 512; then
            printf 'unexpected exact counter acceptance: %s %s\n' "$field" "$mode" >&2; exit 1
        fi
    done
done
for field in requested handles_resolved output.requested output.handle_resolved \
    verify_mlp.requested verify_mlp.handles_resolved verify_attention.requested verify_attention.handles_resolved; do
    for value in false missing; do
        jq --arg path "$field" --arg value "$value" '
            (["stream_forward","gdn_fusion_schedule","canonical_input"] + ($path|split("."))) as $p |
            if $value == "missing" then delpaths([$p]) else setpath($p;false) end' \
            "$OUT/exact-score.json" > "$OUT/dispatch-mutated.json"
        if score_passed "$OUT/dispatch-mutated.json" on fp8 verify 512; then exit 1; fi
    done
done
for key in MESH_SPECIALIZE_GDN_CANONICAL_INPUT MESH_SPECIALIZE_GDN_CANONICAL_OUTPUT \
    MESH_SPECIALIZE_GDN_VERIFY_MLP MESH_SPECIALIZE_GDN_VERIFY_ATTENTION; do
    for value in off missing; do
        jq --arg key "$key" --arg value "$value" '
            if $value == "missing" then del(.environment[$key]) else .environment[$key]="off" end' \
            "$OUT/exact-score.json" > "$OUT/dispatch-mutated.json"
        if score_passed "$OUT/dispatch-mutated.json" on fp8 verify 512; then exit 1; fi
    done
done
for mutation in '.stream_forward.canonical_target.enabled=true' \
    'del(.stream_forward.canonical_target.enabled)' \
    '.stream_forward.gdn_fusion_schedule.canonical_input.full_canonical_precedence=true' \
    'del(.stream_forward.gdn_fusion_schedule.canonical_input.full_canonical_precedence)' \
    '.stream_forward.kv_fp8_direct_launches=0' \
    '.stream_forward.kv_fp8_direct.kv_fp8_grouped.dispatch_count=0' \
    '.score_mode="decode"'; do
    jq "$mutation" "$OUT/exact-score.json" > "$OUT/dispatch-mutated.json"
    if score_passed "$OUT/dispatch-mutated.json" on fp8 verify 512; then exit 1; fi
done
# Decode has the same resolved selectors but must not report verify application.
jq '.score_mode="decode" | .environment.MESH_SPECIALIZE_SCORE_MODE="decode" |
    .stream_forward.gdn_fusion_schedule.canonical_input |= (
        .qkv_enqueues=0 | .z_enqueues=0 | .conv_enqueues=0 | .recorded_conv_enqueues=0 |
        .output.enqueues=0 | .verify_mlp |= with_entries(if (.key|endswith("_enqueues")) then .value=0 else . end) |
        .verify_attention |= with_entries(if (.key|endswith("_enqueues")) then .value=0 else . end))' \
    "$OUT/exact-score.json" > "$OUT/exact-decode.json"
score_passed "$OUT/exact-decode.json" on-decode fp8 decode 512
for field in "${fields[@]}" recorded_conv_enqueues; do
    jq --arg path "$field" 'setpath(["stream_forward","gdn_fusion_schedule","canonical_input"]+($path|split("."));1)' \
        "$OUT/exact-decode.json" > "$OUT/dispatch-mutated.json"
    if score_passed "$OUT/dispatch-mutated.json" on-decode fp8 decode 512; then exit 1; fi
done
# A changed or incomplete frozen selector object cannot admit a different report.
for key in MESH_SPECIALIZE_GDN_CANONICAL_INPUT MESH_SPECIALIZE_GDN_CANONICAL_OUTPUT \
    MESH_SPECIALIZE_GDN_VERIFY_MLP MESH_SPECIALIZE_GDN_VERIFY_ATTENTION; do
    jq --arg key "$key" 'del(.[$key])' "$OUT/candidate-selectors.json" > "$OUT/selectors-partial.json"
    mv "$OUT/selectors-partial.json" "$OUT/candidate-selectors.json"
    if score_passed "$OUT/exact-score.json" on fp8 verify 512; then exit 1; fi
    jq --arg key "$key" '.[$key]="on"' "$OUT/candidate-selectors.json" > "$OUT/selectors-restored.json"
    mv "$OUT/selectors-restored.json" "$OUT/candidate-selectors.json"
done
# The exact control remains a separate decode arm even when a candidate is frozen.
jq --slurpfile control "$CONTROL" '
    .score_mode="decode" | .environment=$control[0].fp8 |
    .profiles.fp8="exact-a8-v1" | .profiles.nvfp4="nvfp4-native-prefill-integer-decode-v1" |
    .profiles.attention="bf16-fp64-v1" |
    .stream_forward |= (
        .fp8_decode_schedule.selected_baseline=1 | .fp8_decode_schedule.selected_a16=0 |
        .fp8_decode_schedule.selected_vector16=0 | .fp8_prefill_schedule.profile_compatible=false |
        .fp8_prefill_schedule.selected_ninfer=0 | .fp8_residual_schedule.selected_fused=0 |
        .nvfp4_swiglu_schedule.selected_a16=0 | .nvfp4_down_decode.selected_a16_add=0 |
        .head_schedule.selected_mma=0 | .gdn_fusion_schedule.selected_norm_gating=0 |
        .gdn_fusion_schedule.selected_conv=0 | .gdn_fusion_schedule.verify_fused_rows_enabled=false |
        .norm_kernel.schedule="legacy" | .decode_norm.schedule="legacy" |
        .prefill_small_kernels.enabled=false | .prefill_residual_norm.enabled=false |
        .verify_schedule.handles_resolved=false | .split_attention=null | .staged_attention=null |
        .prompt_attention=null | .kv_fp8_direct=null | .kv_fp8_direct_launches=0 |
        .kv_fp8_encode_launches=1 | .kv_fp8_decode_launches=1)' \
    "$here/score-dispatch-fixture.json" > "$OUT/control-score.json"
score_passed "$OUT/control-score.json" off fp8 decode 512
# Legacy admissions still require each of their original verify counters.
printf '{}\n' > "$OUT/candidate-selectors.json"
for field in selected_fp8_w16s1 selected_nvfp4_swiglu epilogues.down_add.dispatches \
    epilogues.down_v2.dispatches epilogues.fp8_swiglu.dispatches fp8_pair.launches; do
    jq --arg path "$field" 'setpath(["stream_forward","verify_schedule"]+($path|split("."));0)' \
        "$here/score-dispatch-fixture.json" > "$OUT/dispatch-mutated.json"
    if score_passed "$OUT/dispatch-mutated.json" on fp8 verify 512; then exit 1; fi
done
jq -n '{MESH_SPECIALIZE_GDN_CANONICAL_INPUT:"on",MESH_SPECIALIZE_GDN_CANONICAL_OUTPUT:"on",
    MESH_SPECIALIZE_GDN_VERIFY_MLP:"on",MESH_SPECIALIZE_GDN_VERIFY_ATTENTION:"on"}' > "$OUT/candidate-selectors.json"
# Frozen exact selection cannot fall back to legacy on missing/mismatched environment.
if score_passed "$here/score-dispatch-fixture.json" on fp8 verify 512; then exit 1; fi
printf '{}\n' > "$OUT/candidate-selectors.json"
if score_passed "$OUT/exact-score.json" on fp8 verify 512; then exit 1; fi
score_passed "$here/score-dispatch-fixture.json" on fp8 verify 512
# Explicit expectation is passed directly to jq, not inferred from empty selectors.
policy_score_passed() {
    local report=$1 mode=$2 expectation=${3:-ordinary-exact-default-v1}
    jq -e --arg arm on --arg kv fp8 --arg mode "$mode" --argjson context 512 \
        --arg ordinary_verify_policy_expectation "$expectation" \
        --slurpfile control "$here/exact-control-env.json" \
        --slurpfile corpus "$here/quality-corpus-contract.json" \
        -f "$here/score-dispatch.jq" "$report" >/dev/null
}
for mode in verify decode; do
    source="$OUT/exact-score.json"
    [[ $mode != decode ]] || source="$OUT/exact-decode.json"
    jq 'del(.environment.MESH_SPECIALIZE_GDN_CANONICAL_INPUT,
        .environment.MESH_SPECIALIZE_GDN_CANONICAL_OUTPUT,.environment.MESH_SPECIALIZE_GDN_VERIFY_MLP,
        .environment.MESH_SPECIALIZE_GDN_VERIFY_ATTENTION) |
        .stream_forward.gdn_fusion_schedule.canonical_input.ordinary_verify_policy={
            schema:"ordinary-verify-policy-v1",selection:"ordinary-exact",source:"binary-default",
            effective:{input:true,output:true,mlp:true,attention:true}}' \
        "$source" > "$OUT/policy-$mode.json"
    policy_score_passed "$OUT/policy-$mode.json" "$mode"
    if policy_score_passed "$OUT/policy-$mode.json" "$mode" unknown; then exit 1; fi
    # Even a genuine marker needs the caller's explicit new-default expectation.
    if jq -e --arg arm on --arg kv fp8 --arg mode "$mode" --argjson context 512 \
        --slurpfile control "$here/exact-control-env.json" --slurpfile corpus "$here/quality-corpus-contract.json" \
        -f "$here/score-dispatch.jq" "$OUT/policy-$mode.json" >/dev/null; then exit 1; fi
    for mutation in \
        'del(.stream_forward.gdn_fusion_schedule.canonical_input.ordinary_verify_policy)' \
        '.stream_forward.gdn_fusion_schedule.canonical_input.ordinary_verify_policy=null' \
        '.stream_forward.gdn_fusion_schedule.canonical_input.ordinary_verify_policy.schema="wrong"' \
        '.stream_forward.gdn_fusion_schedule.canonical_input.ordinary_verify_policy.source="explicit-selectors"' \
        '.stream_forward.gdn_fusion_schedule.canonical_input.ordinary_verify_policy.selection="diagnostic"' \
        '.stream_forward.gdn_fusion_schedule.canonical_input.ordinary_verify_policy.effective.input=false' \
        '.stream_forward.canonical_target.enabled=true' \
        '.stream_forward.gdn_fusion_schedule.canonical_input.full_canonical_precedence=true' \
        '.environment.MESH_SPECIALIZE_GDN_CANONICAL_INPUT="on"'; do
        jq "$mutation" "$OUT/policy-$mode.json" > "$OUT/policy-mutated.json"
        if policy_score_passed "$OUT/policy-mutated.json" "$mode"; then exit 1; fi
    done
    for field in "${fields[@]}" recorded_conv_enqueues; do
        # Recorded convolution may legitimately be zero for unrecorded verify;
        # every listed verify application counter must be positive otherwise.
        [[ $mode != verify || $field != recorded_conv_enqueues ]] || continue
        count=0
        [[ $mode != decode ]] || count=1
        jq --arg path "$field" --argjson n "$count" \
            'setpath(["stream_forward","gdn_fusion_schedule","canonical_input"]+($path|split("."));$n)' \
            "$OUT/policy-$mode.json" > "$OUT/policy-mutated.json"
        if policy_score_passed "$OUT/policy-mutated.json" "$mode"; then exit 1; fi
    done
done
# Old explicit four-ON reports remain admitted; a supplied marker must agree.
jq '.stream_forward.gdn_fusion_schedule.canonical_input.ordinary_verify_policy={
    schema:"ordinary-verify-policy-v1",selection:"diagnostic",source:"explicit-selectors",
    effective:{input:true,output:true,mlp:true,attention:true}}' "$OUT/exact-score.json" > "$OUT/policy-explicit.json"
jq -n '{MESH_SPECIALIZE_GDN_CANONICAL_INPUT:"on",MESH_SPECIALIZE_GDN_CANONICAL_OUTPUT:"on",
    MESH_SPECIALIZE_GDN_VERIFY_MLP:"on",MESH_SPECIALIZE_GDN_VERIFY_ATTENTION:"on"}' > "$OUT/candidate-selectors.json"
score_passed "$OUT/policy-explicit.json" on fp8 verify 512
for mutation in \
    '.stream_forward.gdn_fusion_schedule.canonical_input.ordinary_verify_policy.effective.attention=false' \
    '.stream_forward.gdn_fusion_schedule.canonical_input.ordinary_verify_policy.source="binary-default"'; do
    jq "$mutation" "$OUT/policy-explicit.json" > "$OUT/policy-mutated.json"
    if score_passed "$OUT/policy-mutated.json" on fp8 verify 512; then exit 1; fi
done
if policy_score_passed "$OUT/policy-explicit.json" verify; then exit 1; fi
printf '{}\n' > "$OUT/candidate-selectors.json"
score_passed "$here/score-dispatch-fixture.json" on fp8 verify 512
printf 'EXACT_SCORE_ADMISSION_FIXTURES_PASS\n'
# END exact score fixtures

# Quality control is never inferred from current default-on selectors.
CONTROL="$OUT/absent-control.json"
rc=0
(precheck_quality) || rc=$?
[[ $rc == 2 ]]
CONTROL="$OUT/empty-control.json"
printf '{"bf16":{},"fp8":{}}\n' > "$CONTROL"
rc=0
(precheck_quality) || rc=$?
[[ $rc == 2 ]]
CONTROL="$OUT/invalid-control.json"
printf '{"bf16":{"MESH_SPECIALIZE_KV_DTYPE":"bf16"},"fp8":{"MESH_SPECIALIZE_SCORE_MODE":"prefill"}}\n' > "$CONTROL"
rc=0
(precheck_quality) || rc=$?
[[ $rc == 2 ]]
CONTROL="$here/exact-control-env.json"
precheck_control
jq '.bf16.MESH_SPECIALIZE_UNUSED_SELECTOR="off"' "$CONTROL" > "$OUT/unknown-control.json"
CONTROL="$OUT/unknown-control.json"
rc=0
(precheck_control) || rc=$?
[[ $rc == 2 ]]

# Inspect the actual affected-stack command construction without launching CUDA.
(
    ROW_IDS=stack-sanitizer/fp8/auto/memcheck
    ROOT=$OUT X=/unused/xtask P=/unused/probes.ptx ARTIFACT=/unused/model
    SANITIZER=/unused/compute-sanitizer
    run_command() { printf '%s\n' "$@" > "$OUT/stack-command-args.txt"; COMMAND_RC=1; }
    record() { :; }
    for choice in off on; do
        BOUNDARY_TARGET_ARITHMETIC=$choice
        stack_safety fp8 auto memcheck
        grep -Fxq "MESH_SPECIALIZE_CANONICAL_TARGET=$choice" "$OUT/stack-command-args.txt"
        grep -Fxq "$SANITIZER" "$OUT/stack-command-args.txt"
    done
)
# Current-config plumbing; matching synthetic evidence must fail the real checker.
racecheck_suite=$OUT
for scenario in missing matching selector bundle proof counts command dump stale-admission stale-binding stale-verdict; do
    (
        export OUT="$racecheck_suite/racecheck-$scenario"
        mkdir "$OUT"
        ROOT=$OUT X="$OUT/xtask" P="$OUT/ptx" ARTIFACT="$OUT/model" SANITIZER="$OUT/sanitizer"
        RACECHECK_PROFILER="$OUT/profiler" RACECHECK_DISASSEMBLER="$OUT/disassembler" RACECHECK_REPLAY="$OUT/replay"
        export RACECHECK_CONFIG_BF16_AUTO="$OUT/config.json" RACECHECK_MANIFEST_BF16_AUTO="$OUT/manifest.json"
        export RACECHECK_RECEIPTS_BF16_AUTO="$OUT/receipts.json"
        python3 - "$OUT" <<'PY'
import hashlib
import json
from pathlib import Path
import sys
base = Path(sys.argv[1])
def put(name, value):
    path = base / name
    path.write_text(value if isinstance(value, str) else json.dumps(value))
    return path
def ref(path):
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
for name in ('xtask', 'ptx', 'model', 'prompt', 'sanitizer', 'profiler', 'disassembler', 'replay'):
    put(name, name + '\n')
put('candidate-selectors.json', {})
case = dict(prompt_tokens=2049, chunk_rows=2048, capacity=40960, output_tokens=16,
            path='fresh', depth=4, graph='auto', kv='bf16', stop_tokens=[], failure='none')
put('case.json', [case])
config = dict(schema='racecheck-config-v1', scope='boundary-2049', case=case, kv='bf16', graph='auto',
    selectors={}, environment=dict(execution='stream', stream_max_rows=2048,
        canonical_target='off', decode_graph='auto', verify_graph='auto'),
    gpu=dict(device='GPU-fixture', architecture='Fixture', driver='fixture-driver', cuda='fixture-cuda'),
    tools={name: dict(version='fixture', binary=ref(base / name))
        for name in ('sanitizer', 'profiler', 'disassembler', 'replay')},
    inputs={name: ref(base / name) for name in ('xtask', 'ptx', 'model', 'prompt')})
put('config.json', config)
put('manifest.json', dict(schema='racecheck-coverage-v1', config=config))
stack = base / 'stack-sanitizer__bf16__auto__racecheck'
(stack / 'kernel').mkdir(parents=True)
paths = dict(receipt=stack / 'kernel' / 'case-0000.json',
    log=base / 'stack-sanitizer__bf16__auto__racecheck__kernel.log',
    race_command=base / 'stack-sanitizer__bf16__auto__racecheck__kernel.command',
    coverage_command=base / 'stack-sanitizer__bf16__auto__racecheck__kernel__coverage.command',
    raw_dump=stack / 'kernel.dump')
for name, path in paths.items():
    path.write_text('synthetic ' + name + '\n')
(stack / 'families.jsonl').write_text(json.dumps(dict(family='kernel', passed=True,
    exit_code=0, instrumented={'kernel': 1})) + '\n')
put('receipts.json', dict(schema='racecheck-families-v1', config=config,
    families=[dict(tag='kernel', filter='kernel', skip=0, count=None, observed={'kernel': [1]},
        **{name: ref(path) for name, path in paths.items()})]))
(base / 'inputs').mkdir()
(base / 'inputs' / 'wiki-32k.txt').write_bytes((base / 'prompt').read_bytes())
put('identity.xml', '<nvidia_smi_log><driver_version>fixture-driver</driver_version>'
    '<cuda_version>fixture-cuda</cuda_version><gpu><uuid>GPU-fixture</uuid>'
    '<product_architecture>Fixture</product_architecture></gpu></nvidia_smi_log>')
PY
        base="$OUT/stack-sanitizer__bf16__auto__racecheck"
        case $scenario in
            missing) unset RACECHECK_CONFIG_BF16_AUTO;;
            selector) printf '{"MESH_SPECIALIZE_ATTENTION_PREFILL_SLICED":"on"}\n' > "$OUT/candidate-selectors.json";;
            bundle) printf 'changed bundle\n' >> "$X";;
            proof) printf '{"schema":"racecheck-validation-v1","passed":true}\n' > "$OUT/manifest.json";;
            counts) printf '{"family":"kernel","passed":true,"exit_code":0,"instrumented":{"kernel":2}}\n' > "$base/families.jsonl";;
            command) printf 'changed command\n' >> "$OUT/stack-sanitizer__bf16__auto__racecheck__kernel__coverage.command";;
            dump) printf 'changed dump\n' >> "$base/kernel.dump";;
            stale-admission) printf '{"passed":true}\n' > "$base/admission.json";;
            stale-binding) printf '{"passed":true}\n' > "$base/coverage-binding.json";;
            stale-verdict) printf '{"schema":"racecheck-validation-v1","passed":true}\n' > "$base/coverage-validation.json";;
        esac
        # Only GPU identity is mocked; binding and real checker Python runs unchanged.
        run_command() {
            local id=$1; shift
            COMMAND_RC=0
            printf '%q ' "$@" > "$OUT/${id//\//__}.command"
            if [[ $id == */identity ]]; then
                cp "$OUT/identity.xml" "$OUT/${id//\//__}.log"
            else
                "$@" > "$OUT/${id//\//__}.log" 2>&1 || COMMAND_RC=$?
            fi
        }
        if racecheck_coverage bf16 auto "$OUT/case.json" "$base"; then
            printf 'unexpected racecheck acceptance: %s\n' "$scenario" >&2; exit 1
        fi
        case $scenario in
            matching|proof)
                [[ -s $base/coverage-binding.json ]]
                jq -e '.schema=="racecheck-validation-v1" and .passed==false' "$base/coverage-validation.json" >/dev/null;;
            stale-*) [[ ! -e $OUT/stack-sanitizer__bf16__auto__racecheck__identity.command ]];;
            *) [[ ! -e $base/coverage-validation.json ]];;
        esac
        if [[ $scenario != stale-* ]]; then jq -e '.passed==false' "$base/admission.json" >/dev/null; fi
        printf 'RACECHECK_PLUMBING_PASS scenario=%s (no native acceptance)\n' "$scenario"
    )
done
(
    ROW_IDS=quality/bf16/512/on
    run_command() { printf 'unexpected non-stack launch\n' >&2; exit 1; }
    stack_safety bf16 auto racecheck
)
# Selector reuse must validate before copying or launching any family.
(
    OUT="$racecheck_suite/reuse-fail-closed"; mkdir "$OUT"
    ROOT=$OUT X="$OUT/x" P="$OUT/p" ARTIFACT="$OUT/model" SANITIZER="$OUT/san"
    here="$OUT/missing-overlay"; mkdir -p "$here/racecheck-validation"
    RACECHECK_REUSE_BF16_AUTO="$OUT/legacy"; mkdir "$RACECHECK_REUSE_BF16_AUTO"
    RACECHECK_FAMILIES="$OUT/families"; printf 'test\n' > "$RACECHECK_FAMILIES"
    unset CANDIDATE_ENV
    CANDIDATE_ENV=('MESH_SPECIALIZE_GDN_CANONICAL_INPUT=on')
    printf '{}\n' > "$OUT/candidate-selectors.json"
    run_command() { [[ $1 == */reuse-identity ]] || { echo 'unexpected native launch' >&2; exit 1; }; COMMAND_RC=1; }
    record() { printf '%s\n' "$*" > "$OUT/recorded"; }
    stack_racecheck_union bf16 auto
    grep -Fq ' false ' "$OUT/recorded"
)
# Synthetic complete reuse integration: fake replay and device identity only; no native evidence.
reuse_integration_fixture() (
    local reuse_scenario
    for reuse_scenario in success tampered-copy; do
    (
        local here OUT ROOT X P ARTIFACT SANITIZER fixture base tag
        printf -v here %s "$1"
        local RACECHECK_PROFILER RACECHECK_DISASSEMBLER RACECHECK_REPLAY
        local RACECHECK_CONFIG_BF16_AUTO RACECHECK_MANIFEST_BF16_AUTO RACECHECK_RECEIPTS_BF16_AUTO
        local RACECHECK_REUSE_BF16_AUTO RACECHECK_FAMILIES_BF16_AUTO COMMAND_RC
        local -a CANDIDATE_ENV
        OUT="$racecheck_suite/reuse-integration-$reuse_scenario"; mkdir "$OUT"
        fixture="$OUT/fixture"; mkdir "$fixture"
        # Construct the same full generic checker inputs used by the Python contract test.
        # Patch TemporaryDirectory only to keep the synthetic fixture within this test root.
        PYTHONPATH="$here/racecheck-validation" python3 - "$fixture" <<'PYREUSE'
import pathlib, sys
from unittest.mock import patch
import test_reuse
root = pathlib.Path(sys.argv[1])
class OwnedDirectory:
    name = str(root)
    def cleanup(self): pass
with patch('test_check.tempfile.TemporaryDirectory', return_value=OwnedDirectory()):
    fixture = test_reuse.ReuseTest(methodName='test_legacy_marker_cannot_substitute_for_reuse_proof')
    fixture.setUp()
(root / 'inputs').mkdir()
(root / 'inputs' / 'wiki-32k.txt').write_bytes((root / 'prompt').read_bytes())
for family in fixture.families['families']:
    for key in ('race_command', 'coverage_command'):
        path = pathlib.Path(family[key]['path'])
        path.write_text(path.read_text().replace('@' + str(root / 'prompt'), '@' + str(root / 'inputs' / 'wiki-32k.txt')))
        family[key] = fixture.absolute_ref(path)
fixture.refresh()
PYREUSE
        ROOT=$fixture X="$fixture/binary" P="$fixture/binary" ARTIFACT="$fixture/binary" SANITIZER="$fixture/binary"
        RACECHECK_PROFILER="$fixture/binary" RACECHECK_DISASSEMBLER="$fixture/binary" RACECHECK_REPLAY="$fixture/fake-replay"
        printf -v RACECHECK_CONFIG_BF16_AUTO %s "$fixture/config"
        printf -v RACECHECK_MANIFEST_BF16_AUTO %s "$fixture/manifest"
        printf -v RACECHECK_RECEIPTS_BF16_AUTO %s "$fixture/families"
        printf -v RACECHECK_REUSE_BF16_AUTO %s "$fixture/reuse"
        export RACECHECK_FAMILIES_BF16_AUTO="$fixture/list"
        unset CANDIDATE_ENV
        CANDIDATE_ENV=('MESH_SPECIALIZE_ATTENTION_PREFILL_SLICED=on')
        cp "$fixture/selectors" "$OUT/candidate-selectors.json"
        : > "$OUT/rows.jsonl"
        # Replace only nvidia-smi; reuse.py, check.py and shell copy checks stay real.
        run_command() {
            local id=$1; shift
            COMMAND_RC=0
            printf '%q ' "$@" > "$OUT/${id//\//__}.command"
            if [[ $id == */identity || $id == */reuse-identity ]]; then
                cp "$fixture/gpu.xml" "$OUT/${id//\//__}.log"
            else
                "$@" > "$OUT/${id//\//__}.log" 2>&1 || COMMAND_RC=$?
            fi
        }
        if [[ $reuse_scenario == tampered-copy ]]; then
            # Intercept exactly the runner's copied receipt after cp, before its hash check.
            cp() {
                command cp "$@"
                if [[ $1 == "$fixture/reuse/out-full_/case-0000.json" ]]; then
                    printf 'tampered\n' >> "$2"
                fi
            }
        fi
        stack_racecheck_union bf16 auto
        base="$OUT/stack-sanitizer__bf16__auto__racecheck"
        [[ -s $base/reuse-validated.json && -s $base/reuse-validated-after.json ]]
        cmp -s "$base/reuse-validated.json" "$base/reuse-validated-after.json"
        if [[ $reuse_scenario == success ]]; then
            jq -e '.passed == true and .exit_code == 0' "$base/admission.json" >/dev/null
            jq -se 'length==1 and .[0].passed==true and .[0].exit_code==0' "$OUT/rows.jsonl" >/dev/null
            for tag in full_ capped_-s1-c3; do
                cmp -s "$fixture/reuse/out-$tag/case-0000.json" "$base/$tag/case-0000.json"
            done
        else
            jq -e '.passed == false' "$base/admission.json" >/dev/null
            jq -se 'length==1 and .[0].passed==false and .[0].exit_code!=0' "$OUT/rows.jsonl" >/dev/null
            jq -e -s 'any(.[]; .family=="full_" and .passed==false)' "$base/families.jsonl" >/dev/null
        fi
        printf 'SYNTHETIC_SELECTOR_REUSE_INTEGRATION scenario=%s (not native acceptance)\n' "$reuse_scenario"
    )
    done
)
reuse_integration_fixture "$(cd "$(dirname "$0")" && pwd)"
# Partition precedence and startup inventory use the execution resolver.
(
    OUT=$racecheck_suite
    here="$OUT/family-routing"
    mkdir "$here"
    for suffix in BF16_OFF BF16_AUTO FP8_OFF FP8_AUTO; do
        printf '%s\n' "$suffix" > "$here/$suffix"
        name=RACECHECK_FAMILIES_$suffix
        printf -v "$name" '%s' "$here/$suffix"
        export "${name?}"
    done
    printf 'global\n' > "$here/global"
    printf 'bf16 default\n' > "$here/racecheck-families-bf16.txt"
    printf 'fp8 default\n' > "$here/racecheck-families-fp8.txt"
    RACECHECK_FAMILIES=$here/global
    for kv in bf16 fp8; do for graph in off auto; do
        suffix="${kv^^}_${graph^^}"
        [[ $(racecheck_families_path "$kv" "$graph") == "$here/$suffix" ]]
    done; done
    unset RACECHECK_FAMILIES_BF16_OFF
    [[ $(racecheck_families_path bf16 off) == "$here/global" ]]
    unset RACECHECK_FAMILIES
    [[ $(racecheck_families_path bf16 off) == "$here/racecheck-families-bf16.txt" ]]
    unset RACECHECK_FAMILIES_FP8_OFF
    [[ $(racecheck_families_path fp8 off) == "$here/racecheck-families-fp8.txt" ]]
    export RACECHECK_FAMILIES_BF16_OFF="$here/BF16_OFF" RACECHECK_FAMILIES_FP8_OFF="$here/FP8_OFF"
    : > "$OUT/inputs.sha256"
    unset ROW_IDS
    racecheck_family_inputs
    [[ $(wc -l < "$OUT/inputs.sha256") -eq 4 ]]
    for kv in bf16 fp8; do for graph in off auto; do
        suffix="${kv^^}_${graph^^}" key="${kv}_${graph}"
        [[ ${RACECHECK_FROZEN_PATHS[$key]} == "$here/$suffix" ]]
        hash=$(sha256sum "$here/$suffix"); hash=${hash%% *}
        [[ ${RACECHECK_FROZEN_HASHES[$key]} == "$hash" ]]
        grep -Fxq "$hash  $here/$suffix" "$OUT/inputs.sha256"
    done; done
    # Changed overrides cannot redirect execution, and each frozen digest is checked.
    record() { printf '%s\n' "$*" > "$OUT/family-record"; }
    for kv in bf16 fp8; do for graph in off auto; do
        suffix="${kv^^}_${graph^^}" name=RACECHECK_FAMILIES_${kv^^}_${graph^^}
        printf -v "$name" '%s' "$here/global"
        printf 'changed\n' >> "$here/$suffix"
        stack_racecheck_union "$kv" "$graph"
        grep -Fq "$here/$suffix" "$OUT/family-record"
    done; done
    export RACECHECK_FAMILIES_FP8_AUTO="$here/FP8_AUTO"
    : > "$OUT/inputs.sha256"
    RACECHECK_FROZEN_PATHS=() RACECHECK_FROZEN_HASHES=()
    ROW_IDS=boundary/bf16/off/fresh/1/1
    RACECHECK_FAMILIES_BF16_OFF=/nonexistent/never-consult
    racecheck_family_inputs
    [[ ! -s $OUT/inputs.sha256 && ${#RACECHECK_FROZEN_PATHS[@]} == 0 ]]
    ROW_IDS=stack-sanitizer/fp8/auto/racecheck
    racecheck_family_inputs
    [[ $(wc -l < "$OUT/inputs.sha256") -eq 1 ]]
    [[ ${RACECHECK_FROZEN_PATHS[fp8_auto]} == "$here/FP8_AUTO" ]]
)
printf 'QUALIFICATION_SCRIPT_TESTS_PASS evidence=%s\n' "$racecheck_suite"
