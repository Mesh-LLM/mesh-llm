#!/usr/bin/env bash
# Deterministic parser fixtures only; these are not actual CUDA observations.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
filter="$here/speculative-lifetime-admission.jq"
fixture=$(jq -cn '
    def clock($start;$outputs): {
        contract:"raw-ids-call-return-v2",request_enter_ns:$start,result_return_ns:($start+50),
        first_accepted_output_ns:($start+10),last_accepted_output_ns:($start+20),
        readers_complete_ns:($start+30),owners_released_ns:($start+40),
        request_wall_ns:50,accepted_output_wall_ns:10,retained_outputs:$outputs,
        groups:[{ordinal:0,at_ns:($start+10),cumulative_retained_outputs:1,
            completion_policy:"host-observed",terminal:false},
            {ordinal:1,at_ns:($start+20),cumulative_retained_outputs:$outputs,
            completion_policy:"host-observed",terminal:true}]};
    {completed:true,process_id:7,prompt_tokens:106,prompt_token_ids:[range(0;106)],
        warmup:{input_token_ids:[range(0;106)],output_tokens:6,
            generated_token_ids:[range(0;6)],request_timing:clock(0;6)},
        execution:{stream_forward:{mtp_session_reuse:{selected:"off",reused_requests:0}}},
        repetitions:[range(0;2)|{generated_token_ids:[range(0;16)],final_cursor_past:121,
            speculation:{depth:4,stopped:false,discarded_after_stop:0,accepted_per_round:[4,4,4]},
            request_timing:clock(100+100*.;16)}]}')
printf '%s\n' "$fixture" | jq -e --arg reuse off --argjson depth 4 -f "$filter" >/dev/null
for mutation in \
    '.warmup.request_timing.first_accepted_output_ns=null' \
    '.repetitions[0].request_timing.groups[1].ordinal=0' \
    '.repetitions[0].request_timing.groups[0].terminal=true' \
    '.repetitions[0].request_timing.accepted_output_wall_ns=11' \
    '.repetitions[0].request_timing.owners_released_ns=null' \
    '.repetitions[1].request_timing.request_enter_ns=1' \
    '.warmup.input_token_ids=[]' \
    '.repetitions[1].speculation.accepted_per_round=[1]'; do
    if printf '%s\n' "$fixture" | jq "$mutation" | jq -e --arg reuse off --argjson depth 4 -f "$filter" >/dev/null; then
        printf 'invalid lifetime receipt admitted: %s\n' "$mutation" >&2
        exit 1
    fi
done
reused=$(printf '%s\n' "$fixture" | jq '
    .execution.stream_forward.mtp_session_reuse={selected:"on",reused_requests:2} |
    .warmup.request_timing.owners_released_ns=null |
    .repetitions[].request_timing.owners_released_ns=null')
printf '%s\n' "$reused" | jq -e --arg reuse on --argjson depth 4 -f "$filter" >/dev/null
if printf '%s\n' "$reused" | jq '.repetitions[0].request_timing.owners_released_ns=140' |
    jq -e --arg reuse on --argjson depth 4 -f "$filter" >/dev/null; then
    printf 'retained owner falsely admitted as released\n' >&2
    exit 1
fi
printf 'SPECULATIVE_LIFETIME_ADMISSION_TEST_PASS rejected_mutations=9\n'
