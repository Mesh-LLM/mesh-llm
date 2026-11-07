#!/usr/bin/env bash
# Parent-only Linux collection: RT ABS_X ABS_PTX KV GRAPH NEWOUT.
# Required absolute environment: RUNNER_E NSYS SANITIZER PTXAS DISASM REPLAY POLICY_EXPECTATION_JSON COMMAND_SUPERVISOR.
# EXPECTED_INPUT_SHA256SUMS: ordered sha256sum output for SCRIPT,X,P,MODEL,PROMPT,
# runner,checker,NSYS,SANITIZER,PTXAS,DISASM,REPLAY,POLICY_EXPECTATION_JSON,COMMAND_SUPERVISOR (14 inputs).
# >>> collect-v6 policy header
# collect-v6 (2026-11-07): MEMCHECK_ID_DRIFT_POLICY=strict|waive-ids; unset or empty means strict.
# strict behaves exactly like collect-v5. waive-ids additionally admits an ID-CHANGING memcheck-only
# drift and writes a memcheck-drift-waiver-v2 record. waive-ids requires explicit user approval (2026-11-07).
# <<< collect-v6
set -euo pipefail
umask 077

exact_receipt() {
    jq -es --slurpfile expected "$2" --rawfile prompt "$3" '
        def uint: type=="number" and .>=0 and floor==.;
        def ids: type=="array" and all(.[]; uint and .<248320);
        length==1 and (.[0] |
            ($prompt|split(",")|map(gsub("^\\s+|\\s+$";"")|tonumber)) as $ids |
            .schema=="prefill-boundary-v2" and .claim=="phase-b-evidence-only" and
            .all_passed==true and has("error") and .error==null and
            (.request|del(.tokens))==($expected[0][0]|del(.prompt_tokens)) and
            .request.tokens==$ids[:2049] and (.request.tokens|length)==2049 and
            all(.run,.skip; has("failure") and .failure==null) and
            all(.run.continuation,.skip.continuation;
                (.verify_comparisons|type)=="array" and .verify_comparisons==[] and
                (.ordinary_ids|ids) and (.ordinary_ids|length)==16 and
                .ordinary_ids==.speculative_ids and .stopped==false and .discarded_after_stop==0) and
            .run.continuation.ordinary_ids==.skip.continuation.ordinary_ids and
            .execution.canonical_target.enabled==false and
            (.execution.gdn_fusion_schedule.canonical_input as $g |
                $g.ordinary_verify_policy=={schema:"ordinary-verify-policy-v1",selection:"ordinary-exact",source:"binary-default",effective:{input:true,output:true,mlp:true,attention:true}} and
                $g.requested==true and $g.handles_resolved==true and $g.full_canonical_precedence==false and
                all($g.qkv_enqueues,$g.z_enqueues,$g.recorded_conv_enqueues,$g.output.enqueues,
                    $g.verify_mlp.nvfp4_swiglu_enqueues,$g.verify_mlp.nvfp4_down_add_enqueues,
                    $g.verify_mlp.fp8_gate_enqueues,$g.verify_mlp.fp8_up_enqueues,
                    $g.verify_mlp.fp8_silu_enqueues,$g.verify_mlp.fp8_down_add_enqueues,
                    $g.verify_attention.q_with_gate_enqueues,$g.verify_attention.k_enqueues,
                    $g.verify_attention.v_enqueues,$g.verify_attention.output_add_enqueues,
                    $g.verify_attention.split_reduce_enqueues; uint and .>0) and
                $g.output.requested==true and $g.output.handle_resolved==true and
                $g.verify_mlp.requested==true and $g.verify_mlp.handles_resolved==true and
                $g.verify_attention.requested==true and $g.verify_attention.handles_resolved==true and
                (($g.verify_mlp.shared_swiglu.requested // false)==false) and
                (($g.verify_mlp.shared_swiglu.enqueues // 0)==0)))' "$1" >/dev/null
}

exact_replay() {
    local digest
    digest=$(sha256sum "$2"); digest=${digest%% *}
    jq -es --arg digest "$digest" 'length==1 and (.[0] == {
        schema:"prefill-boundary-replay-v1",input_report_sha256:$digest,all_passed:true,
        error:null,claim:"phase-b-evidence-only",
        comparator:"mesh_specialize::kernels::prefill_boundary_check::compare::trials"})' "$1" >/dev/null
}

clean_memcheck() {
    python3 - "$1" <<'PY'
import pathlib
import re
import sys
text = pathlib.Path(sys.argv[1]).read_text(errors='replace')
errors = re.findall(r'(?m)^=========\s+ERROR SUMMARY:\s*([\d,]+) errors\b[^\n]*$', text)
markers = re.findall(r'(?m)^=========\s+ERROR SUMMARY:', text)
bad = re.search(r'(?im)^=========\s+(?:Invalid\b|Uninitialized\b|Misaligned\b|Fatal\b|Error\b(?! SUMMARY)|WARNING\b|RACECHECK SUMMARY:)', text)
if bad or len(errors) != 1 or len(markers) != 1 or int(errors[0].replace(',', '')) != 0:
    raise SystemExit('missing, malformed, duplicate, diagnostic or nonzero memcheck summary')
PY
}

memcheck_contract() {
    python3 - "$@" <<'PYMEMCHECK'
import json
import pathlib
import re
import sys

def need(ok, reason):
    if not ok:
        raise SystemExit('memcheck contract rejected: ' + reason)

def sanitizer_log(text, rc, inventory, coverage=False):
    need(type(rc) is int, 'original_process_exit_type')
    diagnostic = r'(?im)^=+\s+(?:Invalid\b|Uninitialized\b|Misaligned\b|Race reported\b|Potential\b|Barrier error\b|Divergent\b|Fatal\b|Error\b(?! SUMMARY)|WARNING\b|Program hit\b|[A-Za-z_]*API error\b|[A-Za-z_]*API call.*failed\b)'
    need(not re.search(diagnostic, text), 'actual_sanitizer_diagnostic')
    errors = re.findall(r'(?m)^=+\s+ERROR SUMMARY:\s*([0-9][0-9,]*) errors\s*$', text)
    need(text.count('ERROR SUMMARY:') == len(errors) == 1 and
         'RACECHECK SUMMARY:' not in text, 'one_complete_error_summary')
    error_count = int(errors[0].replace(',', ''))
    if not inventory:
        need(rc == 0 and error_count == 0 and not re.search(r'(?m)^=+\s+Launch #', text),
             'clean_no_dump_verdict_required')
        return dict(original_exit=rc, reported_errors=0, clean_verdict=True)
    launches = []; counts = {}; pending = None
    for line in text.splitlines():
        if re.match(r'^=+\s+Launch #', line):
            need(pending is None, 'launch_missing_kernel')
            match = re.fullmatch(r'=+\s+Launch #([0-9]+)\b(.*)', line)
            need(match is not None and 'filtered' not in match[2].lower(),
                 'malformed_or_filtered_unfiltered_inventory')
            ordinal = int(match[1])
            need(not launches or ordinal > launches[-1], 'duplicate_or_unordered_launch')
            launches.append(ordinal); pending = ordinal
        elif re.match(r'^=+\s+Kernel:', line):
            match = re.fullmatch(r'=+\s+Kernel:\s+(\S+)\s*', line)
            need(pending is not None and match is not None, 'unpaired_or_malformed_kernel_record')
            name = match[1]; counts[name] = counts.get(name, 0) + 1; pending = None
    need(pending is None and launches and sum(counts.values()) == len(launches),
         'complete_nonempty_launch_inventory')
    need((rc == 0 and error_count == 0) or (rc == (0 if coverage else 3) and error_count == len(launches)),
         'reviewed_inventory_exit_error_record_alignment')
    return dict(original_exit=rc, reported_errors=error_count,
                total_launches=len(launches), observed_counts=counts,
                observed_ordinals=launches, clean_verdict=False,
                inventory_only=True)

if __name__ == '__main__':
    need(len(sys.argv) == 4 and sys.argv[1] in ('verdict', 'inventory', 'coverage'), 'usage: verdict|inventory|coverage LOG RC')
    need(re.fullmatch(r'0|[1-9][0-9]{0,2}', sys.argv[3]) is not None, 'exit_status_form')
    log = pathlib.Path(sys.argv[2]).read_text(errors='replace')
    print(json.dumps(sanitizer_log(log, int(sys.argv[3]), sys.argv[1] != 'verdict',
                                   sys.argv[1] == 'coverage'), sort_keys=True))
PYMEMCHECK
}

record_environment() {
    env "${CANDIDATE_ENV[@]}" env | LC_ALL=C sort |
        grep -E '^(MESH_SPECIALIZE_|CUDA_VISIBLE_DEVICES=|TMPDIR=|TMP=|TEMP=|CUDA_CACHE_PATH=|XDG_CACHE_HOME=|NODE_COMPILE_CACHE=|BUN_RUNTIME_TRANSPILER_CACHE_PATH=|PYTHONPYCACHEPREFIX=|PYTHONDONTWRITEBYTECODE=)' > "$OUT/effective-environment.txt"
}

collect_command() {
    local id=$1 rc=0; shift
    local stem=$id
    printf '%q ' "$@" > "$OUT/$stem.command"; printf '\n' >> "$OUT/$stem.command"
    ACTIVE_TAG=$stem
    # Wait for the new session leader to confirm setsid before launching work.
    local ready="$OUT/$stem.session-ready" acknowledged="$OUT/$stem.parent-ready"
    mkfifo "$ready" "$acknowledged"
    exec 8<>"$ready"
    exec 7<>"$acknowledged"
    NATIVE_COMMAND_STATUS_RECEIPT="$OUT/$stem.native-status.json" \
        python3 "$SUPERVISOR" "$ROW_LIMIT" "$@" > "$OUT/$stem.log" 2>&1 &
    ACTIVE_PID=$!
    local ready_byte
    if ! IFS= read -r -N 1 -t 15 -u 8 ready_byte || [[ $ready_byte != R ]]; then
        exec 8>&- 7>&-; rm -f "$ready" "$acknowledged"
        printf 'session setup failed\n' >&2
        stop_active TERM
        COMMAND_RC=2
        return 2
    fi
    ACTIVE_READY=1
    # Native execution cannot start until this parent owns the session's group.
    printf 'G' >&7
    exec 8>&- 7>&-; rm -f "$ready" "$acknowledged"
    wait "$ACTIVE_PID" || rc=$?
    printf '%s\n' "$rc" > "$OUT/$stem.exit"
    COMMAND_RC=$rc
    if kill -0 -- "-$ACTIVE_PID" 2>/dev/null; then
        printf 'command group remains after leader exit\n' > "$OUT/$stem.group-error"
        ACTIVE_GROUP=$ACTIVE_PID
        kill -KILL -- "-$ACTIVE_GROUP" 2>/dev/null || :
        ACTIVE_GROUP_UNCERTAIN=1
        if (( COMMAND_RC == 0 )); then COMMAND_RC=2; fi
    fi
    ACTIVE_PID=; ACTIVE_READY=0
    sha256sum "$OUT/$stem.log" "$OUT/$stem.command" > "$OUT/$stem.sha256"
    printf 'COLLECTION_COMMAND id=%s exit=%s\n' "$id" "$COMMAND_RC"
    return "$COMMAND_RC"
}

stop_active() {
    local sig=$1 child_rc=0
    [[ -n $ACTIVE_PID ]] || return 0
    if (( ACTIVE_READY == 1 )); then
        kill -s "$sig" "$ACTIVE_PID" 2>/dev/null || :
        # Bounded event-driven fallback: watcher signals us only if supervisor does not exit.
        local finished="$OUT/$ACTIVE_TAG.supervisor-finished"
        mkfifo "$finished"
        exec 6<>"$finished"
        (if ! IFS= read -r -N 1 -t 30 -u 6; then
            printf 'supervisor reaping deadline exceeded\n' > "$OUT/$ACTIVE_TAG.reap-timeout"
            kill -KILL "$ACTIVE_PID" 2>/dev/null || :
        fi) &
        local watcher=$!
        wait "$ACTIVE_PID" 2>/dev/null || child_rc=$?
        printf 'D' >&6
        wait "$watcher" || ACTIVE_GROUP_UNCERTAIN=1
        [[ ! -e $OUT/$ACTIVE_TAG.reap-timeout ]] || ACTIVE_GROUP_UNCERTAIN=1
        exec 6>&-; rm -f "$finished"
    else
        kill -KILL "$ACTIVE_PID" 2>/dev/null || :
        wait "$ACTIVE_PID" 2>/dev/null || child_rc=$?
    fi
    printf '%s\n' "$child_rc" > "$OUT/$ACTIVE_TAG.exit"
    if (( ACTIVE_READY == 1 && child_rc != 137 )); then ACTIVE_GROUP=$ACTIVE_PID; ACTIVE_GROUP_UNCERTAIN=1; fi
    ACTIVE_PID=; ACTIVE_READY=0
}

collect_signal() {
    local name=$1 code=$2
    trap '' HUP INT TERM
    stop_active "$name"
    printf '%s\n' "$code" > "$OUT/interrupted-command.exit"
    exit "$code"
}

collect_finish() {
    local original=$? final failed=0
    final=$original
    trap - EXIT
    trap '' HUP INT TERM
    set +e
    if [[ -n ${ACTIVE_PID:-} ]]; then stop_active TERM || failed=1; fi
    if (( ACTIVE_GROUP_UNCERTAIN != 0 )); then
        printf 'owned supervisor could not prove reaping; cache retained\n' > "$OUT/cleanup-blocked.txt"
        failed=1
    fi
    if [[ ${OBSERVED:-0} == 1 ]]; then
        snapshot_environment after > "$OUT/snapshot-after.log" 2>&1 || failed=1
        for item in services containers comfy; do
            cmp -s "$OUT/$item-before.txt" "$OUT/$item-after.txt" || failed=1
        done
    fi
    sha256sum -c "$OUT/expected-inputs.sha256" > "$OUT/input-check-after.log" 2>&1 || failed=1
    sha256sum "${INPUTS[@]}" > "$OUT/inputs-after.sha256" || failed=1
    cmp -s "$OUT/inputs-before.sha256" "$OUT/inputs-after.sha256" || failed=1
    if (( ACTIVE_GROUP_UNCERTAIN == 0 )) && [[ -d $SCRATCH && ! -L $SCRATCH && $SCRATCH == "$OUT/owned-cache" ]]; then rm -rf -- "$SCRATCH" || failed=1; fi
    if [[ ! -e $SCRATCH && ! -L $SCRATCH ]]; then
        printf 'OWNED_ROOT_ABSENT=%s\n' "$SCRATCH" > "$OUT/cleanup.txt"
    else failed=1; fi
    [[ $original != 0 || $failed == 0 ]] || final=2
    printf 'original_exit=%s\npostcheck_failed=%s\nfinal_exit=%s\n' "$original" "$failed" "$final" > "$OUT/collector-status.txt"
    (
        cd "$OUT" || exit 2
        # collect-v5: stream names through xargs; a full family root exceeds ARG_MAX (26028 files, 2026-11-07).
        set -o pipefail
        find . -type f ! -name SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum > SHA256SUMS
    ) || {
        [[ $final != 0 ]] || final=2
        printf 'original_exit=%s\npostcheck_failed=1\nfinal_exit=%s\n' "$original" "$final" > "$OUT/collector-status.txt"
    }
    exit "$final"
}

strict_native() {
    local tag=$1 report=$2
    if ! exact_receipt "$report" "$OUT/cases.json" "$PROMPT"; then
        printf 'strict diagnostic-OFF receipt rejected; no drift waiver\n' > "$OUT/$tag-rejection.txt"
        return 1
    fi
    collect_command "$tag-replay" env "${CANDIDATE_ENV[@]}" "$REPLAY" specialize \
        qwen-prefill-boundary-check replay --report "$report" --output "$OUT/$tag-replay.json"
    exact_replay "$OUT/$tag-replay.json" "$report"
}

# Memcheck rows gate on memcheck's own error count; Run/Skip state identity is enforced by the
# synccheck/racecheck rows (KNOWLEDGE/findings/memcheck-state-drift-20261031.md). Waive ONLY the
# known memcheck-only identity drift, and only with every other receipt check intact.
memcheck_native() {
    local tag=$1 report=$2 trace="$OUT/trace-native/case-0000.json"
    local re='\A(target|draft)/[A-Za-z0-9_.]+: first mismatch byte [0-9]+: [0-9]+ != [0-9]+\z'
    local normalized="$OUT/$tag.memcheck-drift-normalized.json" replay_rc=0 replay_exact=false
    if strict_native "$tag" "$report"; then return 0; fi
    jq -es --arg re "$re" 'length==1 and (.[0] | .all_passed==false and (.error|type=="string") and (.error|test($re)))' \
        "$report" >/dev/null || return 1
    # >>> collect-v6 id-drift branch
    if [[ ${MEMCHECK_ID_DRIFT_POLICY:-strict} == waive-ids ]] &&
        ! jq -es --slurpfile t "$trace" 'length==1 and ($t|length)==1 and
            .[0].run.continuation.ordinary_ids==$t[0].run.continuation.ordinary_ids and
            .[0].skip.continuation.ordinary_ids==$t[0].run.continuation.ordinary_ids' "$report" >/dev/null; then
        memcheck_id_drift_waiver "$tag" "$report" "$trace" "$re"
        return
    fi
    # <<< collect-v6
    # Every exact_receipt check except all_passed/error, by running it on a copy with those two normalized.
    jq -e '.all_passed=true | .error=null' "$report" > "$normalized" || return 1
    exact_receipt "$normalized" "$OUT/cases.json" "$PROMPT" || return 1
    # Ordinary ids (both arms) must equal the ids of the already-passed trace report of this collection.
    jq -es --slurpfile t "$trace" 'length==1 and ($t|length)==1 and
        (.[0].run.continuation.ordinary_ids|length)==16 and
        .[0].run.continuation.ordinary_ids==$t[0].run.continuation.ordinary_ids and
        .[0].skip.continuation.ordinary_ids==$t[0].run.continuation.ordinary_ids' "$report" >/dev/null || return 1
    [[ ! -e $OUT/$tag-rejection.txt ]] || mv "$OUT/$tag-rejection.txt" "$OUT/$tag.strict-rejection-before-waiver.txt"
    # The CPU replay would also flag the drift: record the attempt and its exit, never count it as a pass.
    collect_command "$tag-replay" env "${CANDIDATE_ENV[@]}" "$REPLAY" specialize \
        qwen-prefill-boundary-check replay --report "$report" --output "$OUT/$tag-replay.json" || replay_rc=$?
    if exact_replay "$OUT/$tag-replay.json" "$report"; then replay_exact=true; fi
    [[ $ACTIVE_GROUP_UNCERTAIN == 0 ]] || return 1
    jq -n --slurpfile r "$report" --arg tag "$tag" --arg re "$re" --arg report "$report" --arg trace "$trace" \
        --arg rsha "$(sha256sum "$report" | cut -d' ' -f1)" --arg tsha "$(sha256sum "$trace" | cut -d' ' -f1)" \
        --argjson rc "$replay_rc" --argjson exact "$replay_exact" '{
        schema:"memcheck-drift-waiver-v1",tag:$tag,accepted_with_drift:true,
        decision:"memcheck rows gate on memcheck error count; Run/Skip identity enforced by synccheck/racecheck rows",
        waived_error:$r[0].error,waiver_regex:$re,
        report:$report,report_sha256:$rsha,trace_report:$trace,trace_report_sha256:$tsha,
        ordinary_ids:$r[0].run.continuation.ordinary_ids,
        checks_held:["exact_receipt except all_passed/error","ordinary==speculative per arm","run ids==skip ids","ids==trace ids"],
        cpu_replay:{attempted:true,exit:$rc,exact_pass:$exact,counted_as_pass:false}}' > "$OUT/$tag.memcheck-drift.json"
}

# >>> collect-v6 id-drift waiver
# waive-ids only; explicit user approval required (2026-11-07). Admits a memcheck-only drift that CHANGES
# continuation ids. Held: clean_memcheck + 0-error verdict contract (globalverdict only), the drift error regex, the trace report's
# strict receipt and replay (main; re-proven here), well-formed memcheck ids with ordinary==speculative per
# arm, and exact_receipt on a copy with all_passed/error normalized and run/skip ids replaced by trace ids.
memcheck_id_drift_waiver() {
    local tag=$1 report=$2 trace=$3 re=$4 replay_rc=0 replay_exact=false
    local contract="$OUT/$tag.memcheck.json" substituted="$OUT/$tag.memcheck-id-drift-substituted.json" log
    # Only the clean-verdict row has a 0-error memcheck log; dump-mode inventory rows are never waived here.
    case $tag in globalverdict) log="$OUT/global.verdict.log" ;; *) return 1 ;; esac
    [[ ${MEMCHECK_ID_DRIFT_POLICY:-strict} == waive-ids && -s $contract && -s $log ]] || return 1
    clean_memcheck "$log" || return 1
    jq -es 'length==1 and .[0]=={clean_verdict:true,original_exit:0,reported_errors:0}' "$contract" >/dev/null || return 1
    exact_receipt "$trace" "$OUT/cases.json" "$PROMPT" || return 1
    exact_replay "$OUT/trace-replay.json" "$trace" || return 1
    jq -es --slurpfile t "$trace" --arg re "$re" '
        def uint: type=="number" and .>=0 and floor==.;
        def ids16: type=="array" and length==16 and all(.[]; uint and .<248320);
        length==1 and ($t|length)==1 and (.[0] |
            .all_passed==false and (.error|type=="string") and (.error|test($re)) and
            all(.run.continuation,.skip.continuation; (.ordinary_ids|ids16) and .ordinary_ids==.speculative_ids)) and
        (.[0].run.continuation.ordinary_ids!=$t[0].run.continuation.ordinary_ids or
         .[0].skip.continuation.ordinary_ids!=$t[0].skip.continuation.ordinary_ids)' "$report" >/dev/null || return 1
    jq -e --slurpfile t "$trace" '.all_passed=true | .error=null |
        .run.continuation.ordinary_ids=$t[0].run.continuation.ordinary_ids |
        .run.continuation.speculative_ids=$t[0].run.continuation.speculative_ids |
        .skip.continuation.ordinary_ids=$t[0].skip.continuation.ordinary_ids |
        .skip.continuation.speculative_ids=$t[0].skip.continuation.speculative_ids' "$report" > "$substituted" || return 1
    exact_receipt "$substituted" "$OUT/cases.json" "$PROMPT" || return 1
    [[ ! -e $OUT/$tag-rejection.txt ]] || mv "$OUT/$tag-rejection.txt" "$OUT/$tag.strict-rejection-before-waiver.txt"
    collect_command "$tag-replay" env "${CANDIDATE_ENV[@]}" "$REPLAY" specialize \
        qwen-prefill-boundary-check replay --report "$report" --output "$OUT/$tag-replay.json" || replay_rc=$?
    if exact_replay "$OUT/$tag-replay.json" "$report"; then replay_exact=true; fi
    [[ $ACTIVE_GROUP_UNCERTAIN == 0 ]] || return 1
    jq -n --slurpfile r "$report" --slurpfile t "$trace" --slurpfile m "$contract" \
        --arg tag "$tag" --arg policy "$MEMCHECK_ID_DRIFT_POLICY" --arg re "$re" --arg report "$report" --arg trace "$trace" \
        --arg rsha "$(sha256sum "$report" | cut -d' ' -f1)" --arg tsha "$(sha256sum "$trace" | cut -d' ' -f1)" \
        --argjson rc "$replay_rc" --argjson exact "$replay_exact" '
        def firstdiff($a; $b): [range(0; $a|length) as $i | select($a[$i] != $b[$i]) | $i] | first;
        ($r[0].run.continuation.ordinary_ids) as $run | ($r[0].skip.continuation.ordinary_ids) as $skip |
        ($t[0].run.continuation.ordinary_ids) as $trun | ($t[0].skip.continuation.ordinary_ids) as $tskip | {
        schema:"memcheck-drift-waiver-v2",tag:$tag,policy:$policy,accepted_with_id_drift:true,
        approval:"MEMCHECK_ID_DRIFT_POLICY=waive-ids requires explicit user approval (2026-11-07)",
        decision:"memcheck rows gate on memcheck error count; Run/Skip identity enforced by synccheck/racecheck rows",
        waived_error:$r[0].error,waiver_regex:$re,memcheck_contract:$m[0],
        report:$report,report_sha256:$rsha,trace_report:$trace,trace_report_sha256:$tsha,
        run_ids:$run,skip_ids:$skip,trace_ids:{run:$trun,skip:$tskip},
        first_differing_index:{run:firstdiff($run; $trun),skip:firstdiff($skip; $tskip)},
        checks_held:["globalverdict row: clean_memcheck log and memcheck_contract verdict, 0 errors",
            "error matches drift regex with all_passed==false","trace exact_receipt and exact_replay",
            "memcheck ids: 16 per arm, uint < 248320, ordinary==speculative per arm",
            "exact_receipt with all_passed/error normalized and run/skip ids replaced by trace ids"],
        cpu_replay:{attempted:true,exit:$rc,exact_pass:$exact,counted_as_pass:false}}' > "$OUT/$tag.memcheck-drift.json"
}

# <<< collect-v6
# rc 1 from a memcheck run is admissible only as the waived memcheck-only identity drift: the strict
# receipt must fail and memcheck_native must accept it through the drift path (record written).
memcheck_native_drift_only() {
    memcheck_native "$1" "$2" || return 1
    [[ -s $OUT/$1.memcheck-drift.json ]]
}

main() {
    [[ $# == 6 ]] || { printf 'usage: %s RT ABS_X ABS_PTX KV GRAPH NEWOUT\n' "$0" >&2; return 2; }
    # >>> collect-v6 policy validation
    case ${MEMCHECK_ID_DRIFT_POLICY:-strict} in
        strict|waive-ids) ;;
        *) printf 'MEMCHECK_ID_DRIFT_POLICY must be strict or waive-ids\n' >&2; return 2 ;;
    esac
    # <<< collect-v6
    ROOT=$1 X=$2 P=$3 KV=$4 GRAPH=$5 OUT=$6
    [[ $ROOT == /* && $X == /* && $P == /* && $OUT == /* ]]
    [[ $KV == bf16 || $KV == fp8 ]]; [[ $GRAPH == off || $GRAPH == auto ]]
    ROOT=$(cd "$ROOT" && pwd -P)
    [[ $OUT == "$ROOT/evidence/"* && ! -e $OUT && ! -L $OUT ]]
    [[ $(cd "$(dirname "$OUT")" && pwd -P) == "$ROOT/evidence" ]]
    [[ $(basename "$OUT") != . && $(basename "$OUT") != .. ]]
    E=${RUNNER_E:?absolute reviewed runner overlay}
    NSYS=${NSYS:?absolute profiler}; SANITIZER=${SANITIZER:?absolute sanitizer}
    PTXAS=${PTXAS:?absolute assembler}; DISASM=${DISASM:?absolute disassembler}
    REPLAY=${REPLAY:?absolute separately authenticated CPU replay executable}
    SUPERVISOR=${COMMAND_SUPERVISOR:?absolute reviewed native-command-supervisor.py}
    [[ $SUPERVISOR == /* ]] || return 2
    REPLAY_IDENTITY=${REPLAY_IDENTITY:?reviewed replay build/version identity}
    [[ $REPLAY_IDENTITY != *$'\n'* && $REPLAY_IDENTITY != *$'\r'* ]]
    EXPECTED=${EXPECTED_INPUT_SHA256SUMS:?absolute reviewed input/tool digest manifest}
    POLICY=${POLICY_EXPECTATION_JSON:?absolute frozen policy expectation JSON}
    [[ $POLICY == /* ]] || return 2
    MODEL=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
    PROMPT="$ROOT/inputs/wiki-32k.txt"; ROW_LIMIT=${ROW_TIMEOUT:-7200}
    [[ $ROW_LIMIT =~ ^[1-9][0-9]*$ && $E == /* && $EXPECTED == /* && $REPLAY == /* ]]
    INPUTS=("$0" "$X" "$P" "$MODEL" "$PROMPT" "$E/run-qualification.sh"
        "$E/racecheck-validation/check.py" "$NSYS" "$SANITIZER" "$PTXAS" "$DISASM" "$REPLAY" "$POLICY" "$SUPERVISOR")
    local path key
    for path in "${INPUTS[@]}" "$EXPECTED"; do
        [[ $path == /* && -f $path && -s $path && -r $path && $path != *$'\n'* && $path != *$'\r'* ]]
    done
    for path in "$X" "$NSYS" "$SANITIZER" "$PTXAS" "$DISASM" "$REPLAY"; do [[ -x $path ]]; done
    for key in jq sha256sum flock timeout find sort docker systemctl nvidia-smi python3; do command -v "$key" >/dev/null; done
    jq -es 'length==1 and .[0]=={schema:"ordinary-verify-policy-expectation-v1",expectation:"ordinary-exact-default-v1"}' "$POLICY" >/dev/null
    cmp -s "$EXPECTED" <(sha256sum "${INPUTS[@]}")
    [[ -f /tmp/mesh-specialize-gpu0.lock && ! -L /tmp/mesh-specialize-gpu0.lock ]]
    exec 9<>/tmp/mesh-specialize-gpu0.lock
    flock -n 9
    mkdir "$OUT"
    SCRATCH="$OUT/owned-cache"; ACTIVE_PID=; ACTIVE_READY=0; ACTIVE_GROUP=; ACTIVE_GROUP_UNCERTAIN=0; ACTIVE_TAG=; OBSERVED=0
    trap collect_finish EXIT
    trap 'collect_signal HUP 129' HUP; trap 'collect_signal INT 130' INT; trap 'collect_signal TERM 143' TERM
    cp "$EXPECTED" "$OUT/expected-inputs.sha256"
    sha256sum "${INPUTS[@]}" > "$OUT/inputs-before.sha256"
    cmp -s "$OUT/expected-inputs.sha256" "$OUT/inputs-before.sha256"
    sha256sum -c "$OUT/expected-inputs.sha256" > "$OUT/input-check-before.log" 2>&1
    printf '%s\n' "$REPLAY_IDENTITY" > "$OUT/replay-build-version.txt"
    # xtask has no --version route: record supplied authenticated build identity plus binary hash.
    sha256sum "$REPLAY" >> "$OUT/replay-build-version.txt"
    # shellcheck source=/dev/null
    source "$E/run-qualification.sh"
    declare -F snapshot_environment >/dev/null
    for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
    export TMPDIR="$SCRATCH/tmp" TMP="$SCRATCH/tmp" TEMP="$SCRATCH/tmp"
    export CUDA_CACHE_PATH="$SCRATCH/cuda" XDG_CACHE_HOME="$SCRATCH/xdg"
    export NODE_COMPILE_CACHE="$SCRATCH/node" BUN_RUNTIME_TRANSPILER_CACHE_PATH="$SCRATCH/bun"
    export PYTHONPYCACHEPREFIX="$SCRATCH/python" PYTHONDONTWRITEBYTECODE=1
    mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
    CANDIDATE_ENV=(CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream
        MESH_SPECIALIZE_STREAM_MAX_ROWS=2048 "MESH_SPECIALIZE_KV_DTYPE=$KV"
        "MESH_SPECIALIZE_DECODE_GRAPH=$GRAPH" "MESH_SPECIALIZE_VERIFY_GRAPH=$GRAPH"
        MESH_SPECIALIZE_CANONICAL_TARGET=off)
    for key in MESH_SPECIALIZE_GDN_CANONICAL_INPUT MESH_SPECIALIZE_GDN_CANONICAL_OUTPUT MESH_SPECIALIZE_GDN_VERIFY_MLP MESH_SPECIALIZE_GDN_VERIFY_ATTENTION; do
        [[ ! ${!key+x} ]] || { printf 'default selector unexpectedly set: %s\n' "$key" >&2; return 2; }
    done
    readonly -a CANDIDATE_ENV
    printf '%s\n' "${CANDIDATE_ENV[@]}" > "$OUT/child-selectors.txt"
    # >>> collect-v6 policy record
    if [[ ${MEMCHECK_ID_DRIFT_POLICY:-strict} == waive-ids ]]; then
        printf 'MEMCHECK_ID_DRIFT_POLICY=waive-ids\n' > "$OUT/memcheck-id-drift-policy.txt"
    fi
    # <<< collect-v6
    record_environment
    OBSERVED=1
    snapshot_environment before > "$OUT/snapshot-before.log" 2>&1
    [[ $(<"$OUT/comfy-before.txt") == false ]]
    collect_command gpu-identity nvidia-smi -i 0 -q -x
    collect_command gpu-free nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits
    jq -Rse 'split("\n")|length==2 and .[1]=="" and (.[0]|test("^[ \t]*[0-9]+[ \t]*$") and (tonumber>=30000))' "$OUT/gpu-free.log" >/dev/null
    collect_command nsys-version "$NSYS" --version
    collect_command sanitizer-version "$SANITIZER" --version
    collect_command ptxas-version "$PTXAS" --version
    collect_command disassembler-version "$DISASM" --version
    jq -n --arg kv "$KV" --arg graph "$GRAPH" '[{prompt_tokens:2049,chunk_rows:2048,
        capacity:40960,output_tokens:16,path:"fresh",depth:4,graph:$graph,kv:$kv,
        stop_tokens:[],failure:"none"}]' > "$OUT/cases.json"
    local native=(specialize qwen-prefill-boundary-check --artifact "$MODEL"
        --tokens "@$PROMPT" --ptx "$P" --device 0 --cases "$OUT/cases.json")
    collect_command trace "$NSYS" profile --trace=cuda --cuda-graph-trace=node --sample=none \
        --cpuctxsw=none --force-overwrite=false --export=sqlite --output "$OUT/trace" \
        env "${CANDIDATE_ENV[@]}" "$X" "${native[@]}" --output "$OUT/trace-native"
    [[ -s $OUT/trace.nsys-rep && -s $OUT/trace.sqlite ]]
    strict_native trace "$OUT/trace-native/case-0000.json"
    # The memcheck-only drift makes xtask exit 1; capture it so the waiver can decide (not set -e).
    local verdict_rc=0
    collect_command globalverdict env "${CANDIDATE_ENV[@]}" "$SANITIZER" --tool memcheck \
        --error-exitcode 3 --print-limit 0 --show-backtrace no \
        --log-file "$OUT/global.verdict.log" "$X" "${native[@]}" --output "$OUT/global-verdict-native" || verdict_rc=$?
    printf '%s\n' "$verdict_rc" > "$OUT/globalverdict.observed.exit"
    [[ $ACTIVE_GROUP_UNCERTAIN == 0 && $(<"$OUT/globalverdict.exit") == "$verdict_rc" && -s $OUT/globalverdict.sha256 ]]
    [[ $verdict_rc == 0 || $verdict_rc == 1 ]]
    clean_memcheck "$OUT/global.verdict.log"
    memcheck_contract verdict "$OUT/global.verdict.log" 0 > "$OUT/globalverdict.memcheck.json"
    if [[ $verdict_rc == 0 ]]; then
        memcheck_native globalverdict "$OUT/global-verdict-native/case-0000.json"
    else
        memcheck_native_drift_only globalverdict "$OUT/global-verdict-native/case-0000.json"
    fi
    # Dump mode counts every launch as an error: admit rc 3 only via the inventory contract.
    local dump_rc=0
    collect_command globaldump env "${CANDIDATE_ENV[@]}" "$SANITIZER" --tool memcheck \
        --error-exitcode 3 --dump-kernel-launches --print-limit 0 --show-backtrace no \
        --log-file "$OUT/global.dump" "$X" "${native[@]}" --output "$OUT/global-native" || dump_rc=$?
    printf '%s\n' "$dump_rc" > "$OUT/globaldump.observed.exit"
    # Under || errexit is suspended inside collect_command: re-prove its completion records.
    [[ $ACTIVE_GROUP_UNCERTAIN == 0 && $(<"$OUT/globaldump.exit") == "$dump_rc" && -s $OUT/globaldump.sha256 ]]
    [[ $dump_rc == 0 || $dump_rc == 3 ]]
    memcheck_contract inventory "$OUT/global.dump" "$dump_rc" > "$OUT/globaldump.memcheck.json"
    memcheck_native globaldump "$OUT/global-native/case-0000.json"
    collect_command assemble "$PTXAS" --gpu-name sm_120a --opt-level 3 --verbose "$P" --output-file "$OUT/probes.cubin"
    [[ -s $OUT/probes.cubin ]]
    collect_command sass "$DISASM" "$OUT/probes.cubin"
    [[ -s $OUT/sass.log ]]
    printf '%s\n' 'binary-default ordinary-exact diagnostic-OFF boundary trace; no family union or racecheck verdict' \
        'persisted state requires separate CPU replay; full224 per-round diagnostic proof is separate' \
        'cleared diagnostic/shared selectors remain unset, matching final runner configuration' \
        'offline ptxas sm_120a -O3; not driver-JIT SASS' > "$OUT/scope.txt"
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then main "$@"; fi
