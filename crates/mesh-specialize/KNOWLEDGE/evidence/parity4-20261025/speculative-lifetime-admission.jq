# Inputs: --arg reuse off|on --argjson depth 1|4. Applies to the 16-output,
# two-repetition lifetime batch, not general benchmark or EOS admission.
def timestamp: type=="number" and .>=0 and floor==.;
def clock($outputs):
    . as $clock |
    .contract=="raw-ids-call-return-v2" and
    all(.request_enter_ns,.result_return_ns,.first_accepted_output_ns,
        .last_accepted_output_ns,.readers_complete_ns,.request_wall_ns,
        .accepted_output_wall_ns; timestamp) and
    .retained_outputs==$outputs and
    .request_enter_ns<=.first_accepted_output_ns and
    .first_accepted_output_ns<=.last_accepted_output_ns and
    .last_accepted_output_ns<=.readers_complete_ns and
    .readers_complete_ns<=.result_return_ns and
    .request_wall_ns==(.result_return_ns-.request_enter_ns) and
    .accepted_output_wall_ns==(.last_accepted_output_ns-.first_accepted_output_ns) and
    (if $reuse=="off" then (.owners_released_ns|timestamp) and
        .readers_complete_ns<=.owners_released_ns and
        .owners_released_ns<=.result_return_ns
     else .owners_released_ns==null end) and
    (.groups|type)=="array" and (.groups|length)>0 and
    all(range(0;.groups|length); . as $i |
        $clock.groups[$i] as $group |
        $group.ordinal==$i and ($group.at_ns|timestamp) and
        ($group.cumulative_retained_outputs|timestamp) and
        $group.cumulative_retained_outputs>0 and
        $group.cumulative_retained_outputs<=$outputs and
        $group.completion_policy=="host-observed" and
        $group.terminal==($i==($clock.groups|length)-1) and
        (if $i==0 then
            $group.cumulative_retained_outputs==1 and
            $group.at_ns==$clock.first_accepted_output_ns
         else $group.at_ns>=$clock.groups[$i-1].at_ns and
            $group.cumulative_retained_outputs>$clock.groups[$i-1].cumulative_retained_outputs and
            ($group.cumulative_retained_outputs-$clock.groups[$i-1].cumulative_retained_outputs)<=($depth+1)
         end)) and
    .groups[-1].at_ns==.last_accepted_output_ns and
    .groups[-1].cumulative_retained_outputs==$outputs;
. as $report |
($reuse=="off" or $reuse=="on") and ($depth==1 or $depth==4) and
.completed==true and (.process_id|timestamp) and .process_id>0 and
.prompt_tokens==106 and (.prompt_token_ids|length)==106 and
.warmup.input_token_ids==.prompt_token_ids and
(.repetitions|length)==2 and
.warmup.output_tokens==($depth+2) and
(.warmup.generated_token_ids|length)==($depth+2) and
(.warmup.request_timing|clock($depth+2)) and
.execution.stream_forward.mtp_session_reuse.selected==$reuse and
(if $reuse=="on" then .execution.stream_forward.mtp_session_reuse.reused_requests>=2
 else .execution.stream_forward.mtp_session_reuse.reused_requests==0 end) and
all(range(0;2); . as $i |
    $report.repetitions[$i] as $rep |
    ($rep.generated_token_ids|length)==16 and $rep.final_cursor_past==121 and
    $rep.speculation.depth==$depth and $rep.speculation.stopped==false and
    $rep.speculation.discarded_after_stop==0 and
    ($rep.request_timing|clock(16)) and
    (if $i==0 then
        $report.warmup.request_timing.result_return_ns<=$rep.request_timing.request_enter_ns
     else $report.repetitions[$i-1].request_timing.result_return_ns<=$rep.request_timing.request_enter_ns
     end)) and
.repetitions[0].generated_token_ids==.repetitions[1].generated_token_ids and
.repetitions[0].speculation.accepted_per_round==.repetitions[1].speculation.accepted_per_round
