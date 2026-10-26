#!/usr/bin/env bash
# Deterministic parser fixtures only; these are not actual CUDA observations.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
filter="$here/speculative-lifetime-admission.jq"
fixture=$(jq -cn '
    def clock($start;$outputs):
        ([1]+[range(6;$outputs;5)]+[$outputs]) as $counts |
        (2*(($counts|length)-1)) as $span | {
        contract:"raw-ids-call-return-v2",request_enter_ns:$start,result_return_ns:($start+50),
        first_accepted_output_ns:($start+10),last_accepted_output_ns:($start+10+$span),
        readers_complete_ns:($start+30),owners_released_ns:($start+40),
        request_wall_ns:50,accepted_output_wall_ns:$span,retained_outputs:$outputs,
        groups:[range(0;$counts|length)|. as $i |
            {ordinal:$i,at_ns:($start+10+2*$i),cumulative_retained_outputs:$counts[$i],
                completion_policy:"host-observed",terminal:($i==($counts|length)-1)}]};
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
    '.repetitions[1].speculation.accepted_per_round=[1]' \
    '.repetitions[0].request_timing.groups|=[.[0],(.[-1]|.ordinal=1)]'; do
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
depth_one=$(printf '%s\n' "$fixture" | jq '
    def groups($counts):
        . as $clock | .groups=[$counts|to_entries[]|
            {ordinal:.key,at_ns:($clock.request_enter_ns+10+.key),
                cumulative_retained_outputs:.value,completion_policy:"host-observed",
                terminal:(.key==($counts|length)-1)}] |
        .last_accepted_output_ns=.groups[-1].at_ns |
        .accepted_output_wall_ns=(.last_accepted_output_ns-.first_accepted_output_ns);
    .warmup.output_tokens=3 | .warmup.generated_token_ids=[0,1,2] |
    .warmup.request_timing.retained_outputs=3 |
    .warmup.request_timing|=groups([1,3]) |
    .repetitions[].speculation.depth=1 |
    .repetitions[].request_timing|=groups([1,3,5,7,9,11,13,15,16])')
printf '%s\n' "$depth_one" | jq -e --arg reuse off --argjson depth 1 -f "$filter" >/dev/null
if printf '%s\n' "$reused" | jq '.repetitions[0].request_timing.owners_released_ns=140' |
    jq -e --arg reuse on --argjson depth 4 -f "$filter" >/dev/null; then
    printf 'retained owner falsely admitted as released\n' >&2
    exit 1
fi
printf 'SPECULATIVE_LIFETIME_ADMISSION_TEST_PASS rejected_mutations=10\n'
