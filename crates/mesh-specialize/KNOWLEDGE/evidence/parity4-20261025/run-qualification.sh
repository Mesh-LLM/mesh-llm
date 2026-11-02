#!/usr/bin/env bash
# Real serial qualification. Invoke with bash; never reuses or deletes evidence.
set -euo pipefail
# shellcheck source=fresh_racecheck.sh
source "$(dirname "${BASH_SOURCE[0]}")/fresh_racecheck.sh"

operators() {
    printf '%s\n' prefill-small-kernels-check kv-fp8-prompt-mma-v3-check \
        attn-prep-fused-check fp8-gemm-tail-check gdn-prefill-fused-check \
        nvfp4-verify-down-v2-check gdn-verify-v2-check mtp-draft-fp8-kv-check \
        prefill-residual-norm-check kv-fp8-verify-v2-check kv-fp8-grouped-check \
        kv-fp8-prompt-mma-check kv-fp8-verify-mma-check verify-down-add-check \
        verify-fp8-swiglu-check fp8-verify-path-check canonical-fp8-rows-check \
        canonical-fp8-add-rows-check canonical-nvfp4-rows-check canonical-gdn-conv-check \
        canonical-fp8-attention-check canonical-bf16-attention-check
}

inventory() {
    local op kv graph n path depth tool window arm
    while read -r op; do
        printf 'operator/%s\n' "$op"
        for tool in memcheck synccheck racecheck; do printf 'sanitizer/%s/%s\n' "$tool" "$op"; done
    done < <(operators)
    for kv in bf16 fp8; do
        for graph in off auto; do
            printf 'interleaving/%s/%s\n' "$kv" "$graph"
            for path in fresh retained fused retained_fused; do
                for n in 1 2047 2048 2049 4096 8192 32767; do
                    for depth in 1 4; do printf 'boundary/%s/%s/%s/%s/%s\n' "$kv" "$graph" "$path" "$n" "$depth"; done
                done
            done
            for n in first midround; do printf 'eos/%s/%s/%s\n' "$kv" "$graph" "$n"; done
            for n in capacity forward export drain wrongextent; do printf 'failure/%s/%s/%s\n' "$kv" "$graph" "$n"; done
        done
        for window in 512 4096 8192; do
            for arm in off on repeat compare on-decode repeat-decode compare-decode; do
                printf 'quality/%s/%s/%s\n' "$kv" "$window" "$arm"
            done
        done
        for n in story-128 pg19-512; do
            for arm in off on; do printf 'generation/%s/%s/%s\n' "$kv" "$n" "$arm"; done
        done
        for graph in off auto; do
            for tool in memcheck synccheck racecheck; do printf 'stack-sanitizer/%s/%s/%s\n' "$kv" "$graph" "$tool"; done
        done
    done
}

selected() { [[ -z ${ROW_IDS:-} || ,$ROW_IDS, == *",$1,"* ]]; }

phase_selected() {
    local id
    while read -r id; do
        if [[ $id == "$1/"* ]] && selected "$id"; then return 0; fi
    done < "$OUT/required-rows.txt"
    return 1
}

# Freeze selected family paths and their startup digests for the real run.
declare -A RACECHECK_FROZEN_PATHS=() RACECHECK_FROZEN_HASHES=()
racecheck_families_path() {
    local kv=$1 graph=$2 name="RACECHECK_FAMILIES_${1^^}_${2^^}"
    printf '%s\n' "${!name:-${RACECHECK_FAMILIES:-$here/racecheck-families-$kv.txt}}"
}

racecheck_family_inputs() {
    local kv graph key path hash
    for kv in bf16 fp8; do for graph in off auto; do
        selected "stack-sanitizer/$kv/$graph/racecheck" || continue
        [[ -z ${ORDINARY_POLICY_EXPECTATION:-} ]] || continue
        key="${kv}_${graph}"
        path=$(racecheck_families_path "$kv" "$graph")
        require_file "$path"
        hash=$(sha256sum "$path"); hash=${hash%% *}
        RACECHECK_FROZEN_PATHS[$key]=$path
        RACECHECK_FROZEN_HASHES[$key]=$hash
        printf '%s  %s\n' "$hash" "$path" >> "$OUT/inputs.sha256"
    done; done
}

record() {
    local id=$1 rc=$2 passed=$3 report=$4 input=${5:-}
    local digest="" input_digest=""
    if [[ -f $report ]]; then digest=$(sha256sum "$report"); digest=${digest%% *}; fi
    if [[ -f $input ]]; then input_digest=$(sha256sum "$input"); input_digest=${input_digest%% *}; fi
    jq -nc --arg id "$id" --argjson exit_code "$rc" --argjson passed "$passed" \
        --arg report "$report" --arg digest "$digest" --arg input "$input" --arg input_digest "$input_digest" \
        '{id:$id,exit_code:$exit_code,passed:$passed,report:$report,report_sha256:$digest} +
         (if $input == "" then {} else {expected_case:$input,expected_case_sha256:$input_digest} end)' >> "$OUT/rows.jsonl"
}

# Revalidate successful ordinary boundary rows, not EOS/failure or sanitizer rows.
# Store only witnesses whose report AND exact one-element launch case still match.
rejection_witnesses() {
    local id report digest input input_digest actual
    : > "$OUT/rejection-witnesses.jsonl"
    while IFS=$'\t' read -r id report digest input input_digest; do
        selected "$id" || continue
        grep -Fxq "$id" "$OUT/required-rows.txt" || continue
        [[ -f $report && -f $input ]] || continue
        actual=$(sha256sum "$report"); [[ ${actual%% *} == "$digest" ]] || continue
        actual=$(sha256sum "$input"); [[ ${actual%% *} == "$input_digest" ]] || continue
        jq -e --arg id "$id" 'length == 1 and
            (.[0] | ["boundary",.kv,.graph,.path,(.prompt_tokens|tostring),(.depth|tostring)]|join("/")) == $id' \
            "$input" >/dev/null 2>&1 || continue
        case_passed "$report" boundary "$input" || continue
        bash "$here/rejection-validation/check.sh" "$report" "$input" \
            >> "$OUT/rejection-witness-check.log" 2>&1 || continue
        jq -nc --arg id "$id" --arg report "$report" --arg digest "$digest" \
            --arg input "$input" --arg input_digest "$input_digest" \
            '{id:$id,report:$report,report_sha256:$digest,
              expected_case:$input,expected_case_sha256:$input_digest}' >> "$OUT/rejection-witnesses.jsonl"
    done < <(jq -r -s 'group_by(.id)[] | select(length == 1) | .[0] |
        select((.id|startswith("boundary/")) and .passed == true and .exit_code == 0 and
            (.report_sha256|test("^[0-9a-f]{64}$")) and
            (.expected_case|type) == "string" and (.expected_case|length) > 0 and
            (.expected_case_sha256|type) == "string" and (.expected_case_sha256|test("^[0-9a-f]{64}$"))) |
        [.id,.report,.report_sha256,.expected_case,.expected_case_sha256]|@tsv' "$OUT/rows.jsonl")
}

aggregate() {
    local contract_ok=true id report expected actual
    cmp -s <(inventory) "$OUT/required-rows.txt" || contract_ok=false
    jq -e -s --rawfile expected "$OUT/required-rows.txt" '
        ($expected|split("\n")|map(select(length>0))) as $ids |
        all(.[]; . as $row | type=="object" and
            (.id|type)=="string" and ($ids|index($row.id))!=null and
            (.exit_code|type)=="number" and (.exit_code|floor)==.exit_code and
            (.passed|type)=="boolean" and (.report|type)=="string" and
            (.report_sha256|type)=="string" and
            (if .passed then .exit_code==0 and (.report_sha256|test("^[0-9a-f]{64}$")) else true end))
        ' "$OUT/rows.jsonl" >/dev/null || contract_ok=false
    while IFS=$'\t' read -r id report expected; do
        [[ -f $report ]] || { contract_ok=false; continue; }
        actual=$(sha256sum "$report"); actual=${actual%% *}
        [[ "$actual" == "$expected" ]] || contract_ok=false
    done < <(jq -r 'select(.passed == true)|[.id,.report,.report_sha256]|@tsv' "$OUT/rows.jsonl")
    rejection_witnesses
    jq -n --rawfile expected "$OUT/required-rows.txt" --slurpfile rows "$OUT/rows.jsonl" \
        --slurpfile witnesses "$OUT/rejection-witnesses.jsonl" --arg selection "${ROW_IDS:-}" \
        --argjson contract_ok "$contract_ok" --argjson rc "$1" --arg error "${PRECHECK_ERROR:-}" '
        ($expected | split("\n") | map(select(length > 0))) as $ids |
        [$ids[] as $id | ($rows | map(select(.id == $id))) as $found |
          if ($found|length) == 1 then $found[0]
          else {id:$id,passed:false,exit_code:null,report:null,
                reason: (if ($found|length)==0 then "unrun" else "duplicate" end)} end] as $actual |
        {schema:"parity4-qualification-v1", required_ids:$ids, rows:$actual,
         complete: ($contract_ok and $selection == "" and ($witnesses|length)>0 and ($ids|length)>0 and ($actual|all(.passed == true and .exit_code == 0 and (.report_sha256|length)==64)) and $rc == 0),
         all_passed: ($contract_ok and $selection == "" and ($witnesses|length)>0 and ($ids|length)>0 and ($actual|all(.passed == true and .exit_code == 0 and (.report_sha256|length)==64)) and $rc == 0),
         observed_rejection:($witnesses|length>0),rejection_witnesses:$witnesses,
         partial_selection:($selection != ""),
         rejection_limitation:(if $selection != "" then
             "partial ROW_IDS selection: witnesses cover selected rows only; no full qualification"
             elif ($witnesses|length)==0 then "no validated full-depth rejection witness in successful ordinary boundary rows"
             else "" end),
         evidence_and_inventory_valid:$contract_ok,
         failed_ids:[$actual[]|select(.passed != true or .exit_code != 0)|.id],
         unrun_ids:[$actual[]|select(.reason == "unrun")|.id],
         requested_quality_ids:[$ids[]|select(startswith("quality/"))],
         requested_sanitizer_ids:[$ids[]|select(startswith("sanitizer/"))],
         unrun_quality_ids:[$actual[]|select(.reason == "unrun" and (.id|startswith("quality/")))|.id],
         unrun_sanitizer_ids:[$actual[]|select(.reason == "unrun" and (.id|startswith("sanitizer/")))|.id],
         runner_exit_code:$rc,precheck_error:$error,
         claim:"qualification evidence only; no kernel self-certification"}' > "$OUT/qualification.json"
}

service_snapshot_state() {
    local rc=$1 state=$2 load=$3
    if [[ $rc == 4 ]]; then
        [[ $load == not-found ]] || return 1
        printf 'not-found\n'
    else
        [[ $rc == 0 || $rc == 3 ]] || return 1
        printf '%s\n' "$state"
    fi
}

snapshot_environment() {
    local suffix=$1 unit state rc load
    docker ps --format '{{.ID}} {{.Names}}' | LC_ALL=C sort > "$OUT/containers-$suffix.txt" || return 1
    docker inspect --format '{{.State.Running}}' comfyui-mcp > "$OUT/comfy-$suffix.txt" || return 1
    [[ $(<"$OUT/comfy-$suffix.txt") == false ]] || return 1
    for unit in ninfer-qwen38.service battlecity-comfy.service; do
        rc=0; state=$(systemctl --user is-active "$unit") || rc=$?
        load=''
        if [[ $rc == 4 ]]; then
            load=$(systemctl --user show "$unit" -p LoadState --value) || return 1
        fi
        state=$(service_snapshot_state "$rc" "$state" "$load") || return 1
        printf '%s %s\n' "$unit" "$state"
    done > "$OUT/services-$suffix.txt"
}

finish() {
    local rc=$? failed=0
    trap - EXIT
    if [[ ${OBSERVED:-0} == 1 ]]; then
        snapshot_environment after || failed=1
        cmp -s "$OUT/services-before.txt" "$OUT/services-after.txt" || failed=1
        cmp -s "$OUT/containers-before.txt" "$OUT/containers-after.txt" || failed=1
        [[ $failed == 0 ]] || { PRECHECK_ERROR="service/container postcheck failed"; rc=2; }
    fi
    aggregate "$rc"
    if [[ $rc == 0 ]] && ! jq -e '.all_passed == true' "$OUT/qualification.json" >/dev/null; then
        rc=1
        aggregate "$rc"
    fi
    printf 'QUALIFICATION exit=%s report=%s\n' "$rc" "$OUT/qualification.json"
    exit "$rc"
}

require_file() {
    [[ $1 == /* && -f $1 && -r $1 ]] || { PRECHECK_ERROR="missing_required_input: $1"; exit 2; }
}

# Freeze reviewed data, never a shell file or inherited MESH_SPECIALIZE_* values.
freeze_candidate_selectors() {
    local source=${CANDIDATE_SELECTORS:-} digest='' pair
    CANDIDATE_ENV=()
    if [[ -n $source ]]; then
        require_file "$source"
        cp "$source" "$OUT/candidate-selectors.input.json"
        jq -e -s --arg canonical "${BOUNDARY_TARGET_ARITHMETIC:-off}" '
            ["MESH_SPECIALIZE_GDN_CANONICAL_INPUT", "MESH_SPECIALIZE_GDN_CANONICAL_OUTPUT",
             "MESH_SPECIALIZE_GDN_VERIFY_MLP", "MESH_SPECIALIZE_GDN_VERIFY_ATTENTION"] as $keys |
            length == 1 and (.[0] | . as $object | type == "object" and
                all(to_entries[]; (.key == "MESH_SPECIALIZE_ATTENTION_PREFILL_SLICED" or
                    (.key as $key | $keys | index($key) != null)) and
                    (.value == "on" or .value == "off")) and
                (([ $keys[] as $key | select($object | has($key)) ] | length) as $present |
                 $present == 0 or ($present == 4 and
                    ([ $keys[] as $key | $object[$key] ] | all(. == "on")) and
                    $canonical == "off")))' \
            "$OUT/candidate-selectors.input.json" >/dev/null || {
            PRECHECK_ERROR="CANDIDATE_SELECTORS must contain only sliced on|off and an optional coherent four-selector on profile with canonical target off"; exit 2;
        }
        jq -S . "$OUT/candidate-selectors.input.json" > "$OUT/candidate-selectors.json"
        digest=$(sha256sum "$OUT/candidate-selectors.input.json"); digest=${digest%% *}
    else
        printf '{}\n' > "$OUT/candidate-selectors.json"
    fi
    while IFS= read -r pair; do CANDIDATE_ENV+=("$pair"); done < <(
        jq -r 'to_entries[]|"\(.key)=\(.value)"' "$OUT/candidate-selectors.json")
    readonly -a CANDIDATE_ENV
    jq -n --arg source "$source" --arg digest "$digest" \
        --slurpfile selectors "$OUT/candidate-selectors.json" \
        '{schema:"parity4-candidate-selectors-v1",source:(if $source=="" then "absent" else $source end),
          input_sha256:$digest,selectors:$selectors[0],
          absent_selectors:"binary defaults; external MESH_SPECIALIZE_* cleared",
          application:"operator, sanitizer, interleaving, boundary, eos, failure, stack-sanitizer, quality candidate and generation candidate launches only"}' \
        > "$OUT/candidate-selector-provenance.json"
}

validate_ordinary_policy_expectation() {
    fresh_racecheck_environment
    [[ ${ORDINARY_VERIFY_POLICY_EXPECTATION+set} == set ]] || return 0
    [[ $ORDINARY_VERIFY_POLICY_EXPECTATION == ordinary-exact-default-v1 ]] || {
        PRECHECK_ERROR='unknown ORDINARY_VERIFY_POLICY_EXPECTATION'; exit 2;
    }
    [[ ${BOUNDARY_TARGET_ARITHMETIC:-off} == off ]] || {
        PRECHECK_ERROR='ordinary-exact default requires global canonical off'; exit 2;
    }
    local key
    for key in MESH_SPECIALIZE_GDN_CANONICAL_INPUT MESH_SPECIALIZE_GDN_CANONICAL_OUTPUT \
        MESH_SPECIALIZE_GDN_VERIFY_MLP MESH_SPECIALIZE_GDN_VERIFY_ATTENTION; do
        [[ ! -v $key ]] || { PRECHECK_ERROR="new default requires absent startup selector: $key"; exit 2; }
    done
    for key in ${!RACECHECK_REUSE@}; do
        [[ -z ${!key} ]] || { PRECHECK_ERROR="new-policy reuse unsupported: $key"; exit 2; }
    done
}

freeze_ordinary_policy_expectation() {
    validate_ordinary_policy_expectation
    ORDINARY_POLICY_EXPECTATION=${ORDINARY_VERIFY_POLICY_EXPECTATION:-}
    readonly ORDINARY_POLICY_EXPECTATION
    if [[ -n $ORDINARY_POLICY_EXPECTATION ]]; then
        jq -e -s 'length == 1 and .[0] == {}' "$OUT/candidate-selectors.json" >/dev/null || {
            PRECHECK_ERROR='new default requires literal empty candidate selectors'; exit 2;
        }
        local kv graph
        for kv in bf16 fp8; do for graph in off auto; do
            if selected "stack-sanitizer/$kv/$graph/racecheck"; then
                fresh_racecheck_required "$kv" "$graph"
            fi
        done; done
    fi
    jq -n --arg expectation "$ORDINARY_POLICY_EXPECTATION" \
        '{schema:"ordinary-verify-policy-expectation-v1",expectation:(if $expectation=="" then null else $expectation end)}' \
        > "$OUT/ordinary-verify-policy-expectation.json"
}

clear_specialize_environment() {
    local key
    for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
}

candidate_launch() {
    case $1 in
        operator/*|sanitizer/*|interleaving/*|boundary/*|eos/*|failure/*|stack-sanitizer/*) return 0;;
        quality/*/*/on|quality/*/*/repeat|quality/*/*/on-decode|quality/*/*/repeat-decode|generation/*/*/on) return 0;;
        *) return 1;;
    esac
}

precheck_control() {
    require_file "$CONTROL"
    # JSON only: do not execute an unreviewed shell environment file.
    jq -e 'type == "object" and ([keys[]]|sort) == ["bf16","fp8"] and
        all(.[]; type == "object" and length > 0 and
            all(to_entries[]; (.key|test("^MESH_SPECIALIZE_[A-Z0-9_]+$")) and
                (.value|type == "string")) and
            has("MESH_SPECIALIZE_KV_DTYPE") == false and
            has("MESH_SPECIALIZE_SCORE_LOGITS_HASH") == false)' "$CONTROL" >/dev/null || {
        PRECHECK_ERROR="missing_required_input: SOURCECONTROL_ENV must be checked per-KV JSON selector objects"; exit 2;
    }
    jq -e -s '.[0] == .[1]' "$CONTROL" "$here/exact-control-env.json" >/dev/null || {
        PRECHECK_ERROR="SOURCECONTROL_ENV differs from reviewed canonical exact control"; exit 2;
    }
}

precheck_quality() {
    local kv window ref
    precheck_control
    require_file "$STREAMS"
    jq -e '.corpus_id == "ninfer-ppl-1m-v1-slice12k" and
        ([.streams[].id]|sort) == ["ninfer-00","pg19-00","wikitext-00","zhwiki-00"] and
        all(.streams[]; (.domain|type == "string") and (.tokens|length) == 12288 and
            all(.tokens[]; type == "number" and floor == . and . >= 0 and . <= 4294967295))' "$STREAMS" >/dev/null || {
        PRECHECK_ERROR="missing_required_input: pinned four-domain 12288-token quality streams"; exit 2;
    }
    require_file "$COMPARATOR"
    for kv in bf16 fp8; do for window in 512 4096 8192; do
        ref="$REFS/ppl-$kv-c$window-s$((window / 2))/report.json"
        require_file "$ref"
        jq -e --arg kv "$kv" --argjson c "$window" '(.execution.kv_dtype == $kv or
            ($kv == "fp8" and .execution.kv_dtype == "fp8-e4m3-r256")) and
            .execution.context_tokens == $c and .execution.stride_tokens == ($c/2)' "$ref" >/dev/null || {
            PRECHECK_ERROR="missing_required_input: same-KV/window Ninfer report $ref"; exit 2;
        }
    done; done
}

run_command() {
    local id=$1; shift
    local stem=${id//\//__}
    if [[ -n ${ORDINARY_POLICY_EXPECTATION:-} ]]; then
        case $id in
            quality/*/*/off|generation/*/*/off)
                set -- env MESH_SPECIALIZE_GDN_CANONICAL_INPUT=off MESH_SPECIALIZE_GDN_CANONICAL_OUTPUT=off \
                    MESH_SPECIALIZE_GDN_VERIFY_MLP=off MESH_SPECIALIZE_GDN_VERIFY_ATTENTION=off "$@";;
        esac
    fi
    if candidate_launch "$id" && [[ ${CANDIDATE_ENV+set} == set && ${#CANDIDATE_ENV[@]} -gt 0 ]]; then
        set -- env "${CANDIDATE_ENV[@]}" "$@"
    fi
    printf '%q ' "$@" > "$OUT/$stem.command"
    printf '\n' >> "$OUT/$stem.command"
    COMMAND_RC=0
    timeout --kill-after=15s "${ROW_TIMEOUT:-7200}" "$@" > "$OUT/$stem.log" 2>&1 || COMMAND_RC=$?
    sha256sum "$OUT/$stem.log" "$OUT/$stem.command" > "$OUT/$stem.sha256"
    printf 'QUALIFICATION_ROW id=%s exit=%s\n' "$id" "$COMMAND_RC"
}

sanitizer_passed() {
    local tool=$1 log=$2
    [[ -f $log ]] || return 1
    if grep -Eq '(ERROR SUMMARY:[[:space:]]*[1-9][0-9,]* errors|RACECHECK SUMMARY:[[:space:]]*[1-9][0-9,]* hazards|[1-9][0-9,]* warnings\))' "$log"; then
        return 1
    fi
    if [[ $tool == racecheck ]]; then
        grep -Eq 'RACECHECK SUMMARY: 0 hazards displayed \(0 errors, 0 warnings\)' "$log"
    else
        grep -q 'ERROR SUMMARY: 0 errors' "$log"
    fi
}

run_operator() {
    local op=$1 tool=${2:-} id="operator/$1" passed=false
    local prefix=()
    if [[ -n $tool ]]; then
        id="sanitizer/$tool/$op"
        prefix=("$SANITIZER" --tool "$tool" --error-exitcode 3)
    fi
    selected "$id" || return 0
    local report="$OUT/${id//\//__}.json"
    run_command "$id" "${prefix[@]}" "$X" specialize "$op" --ptx "$P" --device 0 --output "$report"
    if [[ $COMMAND_RC == 0 ]] && jq -e '.all_passed == true' "$report" >/dev/null 2>&1; then
        passed=true
        if [[ -n $tool ]]; then
            # A missing final sanitizer summary is not evidence of completion.
            sanitizer_passed "$tool" "$OUT/${id//\//__}.log" || passed=false
        fi
    fi
    record "$id" "$COMMAND_RC" "$passed" "$report"
}

case_passed() {
    local report=$1 kind=$2
    jq -e --arg kind "$kind" --slurpfile expected "$3" '
        . as $receipt |
        (if .request.failure == "none" then "capacity"
         elif .request.failure == "final_drain" then "final_drain"
         elif .request.failure == "wrong_extent_reuse" then "wrong_extent_reuse"
         elif (.request.failure|type) == "object" and (.request.failure|has("forward_at"))
             then {forward:.request.failure.forward_at}
         elif (.request.failure|type) == "object" then {export:.request.failure.export_at}
         else null end) as $site |
        .all_passed == true and .schema == "prefill-boundary-v2" and
        (.request | del(.tokens)) == ($expected[0][0] | del(.prompt_tokens)) and
        (.request.tokens|length) == $expected[0][0].prompt_tokens and
        (if $kind == "failure" then
            all(.run.failure,.skip.failure; .streams_drained == true and .live_readers == 0 and
                .retained_owner == false and .next_request_succeeded == true) and
             $receipt.run.failure.site == $site and $receipt.skip.failure.site == $site
         else all(.run.continuation,.skip.continuation;
             .ordinary_ids == .speculative_ids and (.ordinary_ids|length) > 0) end) and
        (if $kind == "boundary" then
            all(.run.continuation,.skip.continuation;
                (.ordinary_ids|length)==$receipt.request.output_tokens and
                .stopped==false and .discarded_after_stop==0)
         else true end) and
        (if $kind == "first" then all(.run.continuation,.skip.continuation;
            .stopped == true and (.speculative_ids|length) == 1)
         elif $kind == "midround" then all(.run.continuation,.skip.continuation;
            .stopped == true and (.speculative_ids|length) > 1 and
            (.speculative_ids|length) < 16 and .discarded_after_stop > 0)
         else true end)' "$report" >/dev/null 2>&1
}

# Midround EOS uses the discovered short chat prompt: it stops inside the first
# speculative round on both graph partitions (canonical-short-eos-discovery-20261029).
short_eos_fixture() {
    local manifest="$ROOT/inputs/short-eos-fixtures/manifest.json" file="$ROOT/inputs/short-eos-fixtures/ok.txt"
    jq -e '.stop_tokens==[248044,248046]' "$manifest" >/dev/null
    printf '%s  %s\n' "$(jq -r '.prompts[]|select(.name=="ok")|.file_sha256' "$manifest")" "$file" | sha256sum --check --status
    printf '%s' "$file"
}

run_case() {
    local id=$1 input=$2 kind=$3 passed=false
    selected "$id" || return 0
    local dir="$OUT/${id//\//__}"
    local corpus="$ROOT/inputs/wiki-32k.txt"
    [[ $kind == first ]] && corpus="$ROOT/inputs/pg19-8k.txt"
    [[ $kind == midround ]] && corpus=$(short_eos_fixture)
    run_command "$id" env MESH_SPECIALIZE_CANONICAL_TARGET="${BOUNDARY_TARGET_ARITHMETIC:-off}" "$X" specialize qwen-prefill-boundary-check \
        --artifact "$ARTIFACT" --tokens "@$corpus" --ptx "$P" \
        --device 0 --cases "$input" --output "$dir"
    if [[ $COMMAND_RC == 0 ]] && jq -e '.all_passed == true and .cases == 1' "$dir/summary.json" >/dev/null 2>&1 &&
        case_passed "$dir/case-0000.json" "$kind" "$input"; then passed=true; fi
    if [[ -f $dir/case-0000.json ]]; then
        # Keep full report and content-addressed sidecars; compact index avoids copying state.
        jq '{schema,all_passed,error,request:(.request|del(.tokens)),
            run:{failure:.run.failure,continuation:(.run.continuation|{ordinary_ids,speculative_ids,stopped,discarded_after_stop})},
            skip:{failure:.skip.failure,continuation:(.skip.continuation|{ordinary_ids,speculative_ids,stopped,discarded_after_stop})}}' \
            "$dir/case-0000.json" > "$dir/compact.json"
    fi
    record "$id" "$COMMAND_RC" "$passed" "$dir/case-0000.json"
}

boundary_cases() {
    local kv=$1 graph=$2 n path depth id input index=0 selected_count=0 passed
    local generated="$OUT/cases-$kv-$graph.json"
    "$X" specialize qwen-prefill-boundary-check cases "$kv" "$graph" --output "$generated" \
        > "$OUT/cases-$kv-$graph.log" 2>&1 || { PRECHECK_ERROR="native case generator failed"; exit 2; }
    # Compare the entire native inventory, not an arbitrary minimum count.
    jq -n --arg kv "$kv" --arg graph "$graph" '[
        ["fresh","retained","fused","retained_fused"][] as $path |
        [1,2047,2048,2049,4096,8192,32767][] as $n | [1,4][] as $d |
        {prompt_tokens:$n,chunk_rows:2048,capacity:40960,
         output_tokens:(if $n>=8192 then 256 else 16 end),path:$path,depth:$d,
         graph:$graph,kv:$kv,stop_tokens:[],failure:"none"}]' > "$OUT/expected-$kv-$graph.json"
    jq -e -s '.[0] == .[1]' "$generated" "$OUT/expected-$kv-$graph.json" >/dev/null || {
        PRECHECK_ERROR="native case inventory differs: $kv/$graph"; exit 2;
    }
    local batch="$OUT/boundary-$kv-$graph-cases.json" ids="$OUT/boundary-$kv-$graph-ids.txt"
    local dir="$OUT/boundary-$kv-$graph"
    : > "$ids"
    printf '[]\n' > "$batch"
    for path in fresh retained fused retained_fused; do
        for n in 1 2047 2048 2049 4096 8192 32767; do for depth in 1 4; do
            id="boundary/$kv/$graph/$path/$n/$depth"
            if selected "$id"; then
                printf '%s\n' "$id" >> "$ids"
                jq --argjson i "$index" --slurpfile generated "$generated" \
                    '. + [$generated[0][$i]]' "$batch" > "$batch.next"
                mv "$batch.next" "$batch"
                selected_count=$((selected_count + 1))
            fi
            index=$((index + 1))
        done; done
    done
    [[ $selected_count -gt 0 ]] || return 0
    run_command "boundary/$kv/$graph" env MESH_SPECIALIZE_CANONICAL_TARGET="${BOUNDARY_TARGET_ARITHMETIC:-off}" "$X" specialize qwen-prefill-boundary-check \
        --artifact "$ARTIFACT" --tokens "@$ROOT/inputs/wiki-32k.txt" --ptx "$P" \
        --device 0 --cases "$batch" --output "$dir"
    index=0
    while read -r id; do
        local report
        printf -v report '%s/case-%04d.json' "$dir" "$index"
        input="$OUT/boundary-$kv-$graph-$index.json"
        jq --argjson i "$index" '[.[$i]]' "$batch" > "$input"
        passed=false
        # Preserve each real row verdict even if a different row failed the process.
        if jq -e --argjson n "$selected_count" '.cases == $n' "$dir/summary.json" >/dev/null 2>&1 &&
            case_passed "$report" boundary "$input"; then passed=true; fi
        if [[ -f $report ]]; then
            jq '{schema,all_passed,error,request:(.request|del(.tokens)),
                ordinary_ids:.run.continuation.ordinary_ids,
                speculative_ids:.run.continuation.speculative_ids}' "$report" > "${report%.json}.compact.json"
        fi
        record "$id" "$COMMAND_RC" "$passed" "$report" "$input"
        index=$((index + 1))
    done < "$ids"
}

edge_cases() {
    local kv=$1 graph=$2 kind input n path capacity failure
    for kind in first midround capacity forward export drain wrongextent; do
        n=2049; path=retained_fused; capacity=40960; failure='"none"'
        case $kind in
            first) n=2047; path=fresh;;
            midround) path=fresh; n=$(jq -er '.prompts[]|select(.name=="ok")|.prompt_tokens' "$ROOT/inputs/short-eos-fixtures/manifest.json");;
            capacity) capacity=2068;;
            forward) failure='{"forward_at":0}';;
            export) failure='{"export_at":1}';;
            drain) failure='"final_drain"';;
            wrongextent) failure='"wrong_extent_reuse"';;
        esac
        input="$OUT/edge-$kv-$graph-$kind.json"
        jq -n --arg kv "$kv" --arg graph "$graph" --arg path "$path" --arg kind "$kind" \
            --argjson n "$n" --argjson capacity "$capacity" --argjson failure "$failure" \
            '[{prompt_tokens:$n,chunk_rows:2048,capacity:$capacity,output_tokens:16,
               path:$path,depth:4,graph:$graph,kv:$kv,failure:$failure,
               stop_tokens:(if $kind == "first" or $kind == "midround" then [248044,248046] else [] end)}]' > "$input"
        if [[ $kind == first || $kind == midround ]]; then
            run_case "eos/$kv/$graph/$kind" "$input" "$kind"
        else run_case "failure/$kv/$graph/$kind" "$input" failure; fi
    done
}

score_passed() {
    local policy_args=()
    if [[ -n ${ORDINARY_POLICY_EXPECTATION:-} ]]; then
        if [[ $2 == off ]]; then
            jq -e '.environment as $env | all(["MESH_SPECIALIZE_GDN_CANONICAL_INPUT",
                "MESH_SPECIALIZE_GDN_CANONICAL_OUTPUT","MESH_SPECIALIZE_GDN_VERIFY_MLP",
                "MESH_SPECIALIZE_GDN_VERIFY_ATTENTION"][]; . as $key | $env[$key] == "off")' \
                "$1" >/dev/null 2>&1 || return 1
        else
            policy_args=(--arg ordinary_verify_policy_expectation "$ORDINARY_POLICY_EXPECTATION")
        fi
    fi
    if [[ $2 != off ]]; then
        jq -e --slurpfile selectors "$OUT/candidate-selectors.json" '
            .environment as $env |
            ["MESH_SPECIALIZE_GDN_CANONICAL_INPUT", "MESH_SPECIALIZE_GDN_CANONICAL_OUTPUT",
             "MESH_SPECIALIZE_GDN_VERIFY_MLP", "MESH_SPECIALIZE_GDN_VERIFY_ATTENTION"] |
            all(.[]; . as $key | if $selectors[0] | has($key) then
                $env[$key] == $selectors[0][$key] else ($env | has($key) | not) end)' \
            "$1" >/dev/null 2>&1 || return 1
    fi
    jq -e "${policy_args[@]}" --arg arm "$2" --arg kv "$3" --arg mode "$4" --argjson context "$5" \
        --slurpfile control "$CONTROL" --slurpfile corpus "$here/quality-corpus-contract.json" \
        -f "$here/score-dispatch.jq" "$1" >/dev/null 2>&1
}

quality() {
    local kv=$1 window=$2 arm id dest passed env_pair
    for arm in off on repeat on-decode repeat-decode; do
        id="quality/$kv/$window/$arm"
        selected "$id" || continue
        dest="$OUT/${id//\//__}"
        local control_env=()
        if [[ $arm == off ]]; then
            while IFS= read -r env_pair; do control_env+=("$env_pair"); done < <(
                jq -r --arg kv "$kv" '.[$kv]|to_entries[]|"\(.key)=\(.value)"' "$CONTROL")
        fi
        local score_mode=verify
        [[ $arm == off || $arm == *-decode ]] && score_mode=decode
        run_command "$id" env "${control_env[@]}" MESH_SPECIALIZE_SPECULATION=off \
            MESH_SPECIALIZE_SCORE_MODE="$score_mode" MESH_SPECIALIZE_SCORE_LOGITS_HASH=on \
            "$X" specialize qwen-model-score --artifact "$ARTIFACT" --streams "$STREAMS" \
            --context "$window" --stride "$((window/2))" --ptx "$P" --device 0 --output "$dest"
        passed=false
        if [[ $COMMAND_RC == 0 ]] && score_passed "$dest/manifest.json" "$arm" "$kv" "$score_mode" "$window"; then passed=true; fi
        record "$id" "$COMMAND_RC" "$passed" "$dest/manifest.json"
    done
    for arm in compare compare-decode; do
        id="quality/$kv/$window/$arm"
        selected "$id" || continue
        dest="$OUT/${id//\//__}.json"
        local candidate=on repeat=repeat compare_options=()
        if [[ $arm == compare-decode ]]; then
            candidate="on-decode"; repeat="repeat-decode"; compare_options=(--decode-only)
        fi
        run_command "$id" python3 "$COMPARATOR" --control "$OUT/quality__${kv}__${window}__off" \
            --candidate "$OUT/quality__${kv}__${window}__$candidate" --repeat "$OUT/quality__${kv}__${window}__$repeat" \
            --ninfer "$REFS/ppl-$kv-c$window-s$((window/2))/report.json" "${compare_options[@]}" --output "$dest"
        passed=false
        if [[ $COMMAND_RC == 0 ]] && jq -e '.verdict == "PASS" and (.gates|length)>0 and
            all(.gates[]; .status == "PASS") and .score_record_repeatable == true and
            .overall.nll_relative_increase <= 0.001' "$dest" >/dev/null 2>&1; then passed=true; fi
        record "$id" "$COMMAND_RC" "$passed" "$dest"
    done
}

generation() {
    local kv=$1 name=$2 arm id report passed pair
    for arm in off on; do
        id="generation/$kv/$name/$arm"
        selected "$id" || continue
        report="$OUT/${id//\//__}.json"
        local control_env=()
        if [[ $arm == off ]]; then
            while IFS= read -r pair; do control_env+=("$pair"); done < <(
                jq -r --arg kv "$kv" '.[$kv]|to_entries[]|"\(.key)=\(.value)"' "$CONTROL")
        fi
        run_command "$id" env "${control_env[@]}" MESH_SPECIALIZE_SPECULATION=off \
            "$X" specialize qwen-model-bench --artifact "$ARTIFACT" \
            --tokens "@$ROOT/inputs/$name.txt" --output-tokens 256 --repetitions 1 \
            --ptx "$P" --device 0 --output "$report" --capacity 40960
        passed=false
        if [[ $COMMAND_RC == 0 ]] && jq -e '.completed == true and
            (.repetitions[0].generated_token_ids|length)==256' "$report" >/dev/null 2>&1; then passed=true; fi
        if [[ $arm == on && $passed == true ]]; then
            generation_passed "$OUT/generation__${kv}__${name}__off.json" "$report" || passed=false
        fi
        record "$id" "$COMMAND_RC" "$passed" "$report"
    done
}

generation_passed() {
    jq -e -s '
        def loop8: . as $t | any(range(0; ([length-23,0]|max));
            . as $i | all(range(0;8); . as $j |
                $t[$i+$j] == $t[$i+8+$j] and $t[$i+$j] == $t[$i+16+$j]));
        def runaway: . as $t | any(range(0; ([length-7,0]|max));
            . as $i | all($t[$i:$i+8][]; . >= 248044));
        .[0].repetitions[0].generated_token_ids as $control |
        .[1].repetitions[0].generated_token_ids as $candidate |
        ($candidate|length)==256 and ($control|length)==256 and
        (($candidate|loop8|not) or ($control|loop8)) and
        (($candidate|runaway|not) or ($control|runaway))' "$1" "$2" >/dev/null 2>&1
}

stack_safety() {
    local kv=$1 graph=$2 tool=$3 id="stack-sanitizer/$1/$2/$3" passed=false
    selected "$id" || return 0
    if [[ $tool == racecheck ]]; then stack_racecheck_union "$kv" "$graph"; return 0; fi
    local cases="$OUT/stack-$kv-$graph-$tool-cases.json" dir="$OUT/${id//\//__}"
    jq -n --arg kv "$kv" --arg graph "$graph" '[{prompt_tokens:2049,chunk_rows:2048,
        capacity:40960,output_tokens:16,path:"fresh",depth:4,graph:$graph,kv:$kv,
        stop_tokens:[],failure:"none"}]' > "$cases"
    run_command "$id" env MESH_SPECIALIZE_CANONICAL_TARGET="${BOUNDARY_TARGET_ARITHMETIC:-off}" \
        "$SANITIZER" --tool "$tool" --error-exitcode 3 "$X" specialize \
        qwen-prefill-boundary-check --artifact "$ARTIFACT" --tokens "@$ROOT/inputs/wiki-32k.txt" \
        --ptx "$P" --device 0 --cases "$cases" --output "$dir"
    if [[ $COMMAND_RC == 0 ]] && case_passed "$dir/case-0000.json" boundary "$cases"; then
        if sanitizer_passed "$tool" "$OUT/${id//\//__}.log"; then passed=true; fi
    elif [[ $tool == memcheck ]] && memcheck_only_identity_drift "$dir/case-0000.json"; then
        # Decision 2026-10-31: under memcheck, Run/Skip state identity drifts by <=4.2e-4 in 14/24
        # trials with any kernel filter (including one matching nothing). It drifts 0/6 times without
        # a sanitizer and 0/1 under initcheck (gdn-repro2-20261031). Memcheck rows therefore gate on
        # memcheck's own error count; identity is enforced by the synccheck/racecheck rows of this case.
        if sanitizer_passed "$tool" "$OUT/${id//\//__}.log"; then passed=true; fi
    fi
    record "$id" "$COMMAND_RC" "$passed" "$dir/case-0000.json"
}

racecheck_policy_config_matches() {
    python3 - "$here/racecheck-validation/check.py" "$1" \
        "$OUT/ordinary-verify-policy-expectation.json" "$OUT/candidate-selectors.json" \
        "${ORDINARY_POLICY_EXPECTATION:-}" <<'PYPOLICY'
import importlib.util
from pathlib import Path
import sys
checker, config, frozen, selectors, expected = sys.argv[1:]
spec = importlib.util.spec_from_file_location('racecheck_policy_checker', checker)
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)
try:
    c.require(expected in ('', 'ordinary-exact-default-v1'), 'unknown runner policy expectation')
    value = c.load(config)
    c.require(type(value) is dict, 'config must be an object')
    policy = value.get('ordinary_verify_policy_expectation')
    c.require(policy == (expected or None), 'config policy differs from runner expectation')
    receipt = Path(frozen)
    if receipt.exists():
        r = c.load(receipt)
        c.obj(r, ('schema', 'expectation'), 'frozen policy expectation')
        c.require(r['schema'] == 'ordinary-verify-policy-expectation-v1' and
                  r['expectation'] == (expected or None), 'frozen policy differs from runner expectation')
    else:
        c.require(not expected, 'new policy requires frozen expectation receipt')
    if expected:
        c.require(c.load(selectors) == {} and value.get('selectors') == {}, 'new policy requires empty selectors')
        c.require(type(value.get('environment')) is dict and
                  value['environment'].get('canonical_target') == 'off', 'new policy requires canonical off')
except (c.Invalid, OSError, ValueError, TypeError, KeyError) as exc:
    print('racecheck policy binding failed: ' + str(exc), file=sys.stderr)
    sys.exit(1)
PYPOLICY
}

# Bind reviewed sidecars to current-run artifacts, then run the real union checker.
racecheck_coverage() {
    local kv=$1 graph=$2 cases=$3 base=$4 id="stack-sanitizer/$1/$2/racecheck"
    local suffix="${1^^}_${2^^}" config_var manifest_var receipts_var config manifest receipts output rc=1
    config_var="RACECHECK_CONFIG_$suffix"; manifest_var="RACECHECK_MANIFEST_$suffix"
    receipts_var="RACECHECK_RECEIPTS_$suffix"
    config=${!config_var:-}; manifest=${!manifest_var:-}; receipts=${!receipts_var:-}
    for output in admission.json coverage-binding.json coverage-validation.json; do
        if [[ -e $base/$output || -L $base/$output ]]; then
            printf 'racecheck output already exists: %s\n' "$base/$output" >&2
            return 1
        fi
    done
    if [[ $config != /* || $manifest != /* || $receipts != /* ||
          ! -s $config || ! -s $manifest || ! -s $receipts ]]; then
        jq -n '{passed:false,error:"missing absolute per-KV/graph racecheck sidecars"}' > "$base/admission.json"
        return 1
    fi
    if ! racecheck_policy_config_matches "$config"; then
        jq -n '{passed:false,error:"racecheck config/frozen policy mismatch"}' > "$base/admission.json"
        return 1
    fi
    run_command "$id/identity" nvidia-smi -i 0 -q -x
    if [[ $COMMAND_RC == 0 ]]; then
        run_command "$id/admission" python3 - "$here/racecheck-validation/check.py" \
            "$config" "$manifest" "$receipts" "$cases" "$OUT/candidate-selectors.json" \
            "$X" "$P" "$ARTIFACT" "$ROOT/inputs/wiki-32k.txt" "$SANITIZER" \
            "${RACECHECK_PROFILER:-}" "${RACECHECK_DISASSEMBLER:-}" "${RACECHECK_REPLAY:-}" \
            "$OUT/${id//\//__}__identity.log" "$base" "${BOUNDARY_TARGET_ARITHMETIC:-off}" "$kv" "$graph" \
            "$OUT/ordinary-verify-policy-expectation.json" "${ORDINARY_POLICY_EXPECTATION:-}" <<'PY'
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET
(checker, config, manifest, receipts, cases, selectors, xtask, ptx, model, prompt,
 sanitizer, profiler, disassembler, replay, identity, base, canonical, kv, graph,
 policy_receipt, expected_policy) = sys.argv[1:]
base = Path(base)
config = Path(config).resolve()
spec = importlib.util.spec_from_file_location('racecheck_checker', checker)
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)
def ref(path):
    path = Path(path).resolve()
    c.require(path.is_file() and path.stat().st_size > 0, 'missing artifact: ' + str(path))
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return dict(path=str(path), sha256=h.hexdigest())
try:
    frozen = {name: ref(path) for name, path in (
        ('config', config), ('manifest', manifest), ('receipts', receipts), ('checker', checker),
        ('cases', cases), ('selectors', selectors), ('identity', identity),
        ('runner_families', base / 'families.jsonl'))}
    current = c.load(config)
    c.config(current, config.parent)
    c.require(expected_policy in ('', 'ordinary-exact-default-v1'), 'unknown current policy')
    c.require(current.get('ordinary_verify_policy_expectation') == (expected_policy or None),
              'current policy expectation mismatch')
    if Path(policy_receipt).exists():
        frozen['ordinary_verify_policy_expectation'] = ref(policy_receipt)
        policy = c.load(policy_receipt)
        c.obj(policy, ('schema', 'expectation'), 'frozen policy expectation')
        c.require(policy['schema'] == 'ordinary-verify-policy-expectation-v1' and
                  policy['expectation'] == (expected_policy or None), 'frozen current policy mismatch')
    else:
        c.require(not expected_policy, 'missing current policy receipt')
    c.require(current['kv'] == kv and current['graph'] == graph, 'current KV/graph mismatch')
    c.require(c.load(cases) == [current['case']], 'current case mismatch')
    c.require(current['selectors'] == c.load(selectors), 'current selectors mismatch')
    c.require(current['environment'] == dict(execution='stream', stream_max_rows=2048,
        canonical_target=canonical, decode_graph=graph, verify_graph=graph), 'current environment mismatch')
    for name, path in (('xtask', xtask), ('ptx', ptx), ('model', model), ('prompt', prompt)):
        frozen[name] = ref(path)
        c.require(current['inputs'][name]['sha256'] == frozen[name]['sha256'], 'current input mismatch: ' + name)
    for name, path in (('sanitizer', sanitizer), ('profiler', profiler),
                       ('disassembler', disassembler), ('replay', replay)):
        c.require(bool(path) and Path(path).is_absolute(), 'missing current tool: ' + name)
        frozen['tool_' + name] = ref(path)
        c.require(current['tools'][name]['binary']['sha256'] == frozen['tool_' + name]['sha256'],
                  'current tool mismatch: ' + name)
    root = ET.parse(identity).getroot()
    gpu = root.findall('gpu')
    c.require(len(gpu) == 1, 'expected one GPU identity')
    actual_gpu = dict(device=gpu[0].findtext('uuid'), architecture=gpu[0].findtext('product_architecture'),
                      driver=root.findtext('driver_version'), cuda=root.findtext('cuda_version'))
    c.require(all(type(v) is str and v.strip() for v in actual_gpu.values()), 'incomplete GPU identity')
    c.require(current['gpu'] == actual_gpu, 'current GPU mismatch')
    families = c.load(receipts)
    c.require(families['config'] == current, 'family configuration mismatch')
    rows = [json.loads(line) for line in (base / 'families.jsonl').read_text().splitlines()]
    c.require(bool(rows) and all(row['passed'] is True and row['exit_code'] == 0 for row in rows), 'runner family failure')
    actual = {row['family']: row for row in rows}
    c.require(len(actual) == len(rows), 'duplicate runner family')
    c.require(sorted(actual) == sorted(f['tag'] for f in families['families']), 'family set mismatch')
    for family in families['families']:
        tag, filt, skip, count = (family[k] for k in ('tag', 'filter', 'skip', 'count'))
        tags = [filt] if count is None else ([f'{filt}-c{count}'] if skip == 0 else []) + [f'{filt}-s{skip}-c{count}']
        c.require(tag in tags and (count is not None or skip == 0), 'family window mismatch')
        c.require(actual[tag]['instrumented'] == {name: len(ids) for name, ids in family['observed'].items()},
                  'runner instrumented counts mismatch')
        stem = f'stack-sanitizer/{kv}/{graph}/racecheck/{tag}'.replace('/', '__')
        for name, path in (('receipt', base / tag / 'case-0000.json'), ('log', base.parent / (stem + '.log')),
                           ('race_command', base.parent / (stem + '.command')),
                           ('coverage_command', base.parent / (stem + '__coverage.command')),
                           ('raw_dump', base / (tag + '.dump'))):
            frozen[tag + '/' + name] = ref(path)
            c.require(family[name]['sha256'] == frozen[tag + '/' + name]['sha256'], 'runner artifact mismatch: ' + name)
    with (base / 'coverage-binding.json').open('x') as output:
        json.dump(dict(schema='racecheck-runner-binding-v1', artifacts=frozen), output, sort_keys=True)
    subprocess.run([sys.executable, checker, str(config), manifest, receipts,
                    str(base / 'coverage-validation.json')], check=True)
    verdict = c.load(base / 'coverage-validation.json')
    c.require(verdict.get('schema') == 'racecheck-validation-v1' and verdict.get('passed') is True, 'invalid checker verdict')
    for artifact in frozen.values():
        c.require(ref(artifact['path']) == artifact, 'artifact changed during validation')
except (c.Invalid, OSError, ValueError, TypeError, KeyError, AttributeError, ET.ParseError, subprocess.SubprocessError) as exc:
    print('racecheck admission failed: ' + str(exc), file=sys.stderr)
    sys.exit(1)
PY
        [[ $COMMAND_RC != 0 ]] || rc=0
    fi
    local bd='' vd=''
    if [[ -f $base/coverage-binding.json ]]; then bd=$(sha256sum "$base/coverage-binding.json"); bd=${bd%% *}; fi
    if [[ -f $base/coverage-validation.json ]]; then vd=$(sha256sum "$base/coverage-validation.json"); vd=${vd%% *}; fi
    jq -n --argjson rc "$rc" --arg binding "$base/coverage-binding.json" --arg bd "$bd" \
        --arg validation "$base/coverage-validation.json" --arg vd "$vd" \
        '{schema:"racecheck-runner-admission-v1",passed:($rc==0),exit_code:$rc,
          binding:$binding,binding_sha256:$bd,validation:$validation,validation_sha256:$vd,
          error:(if $rc==0 then null else "current-config coverage admission failed; inspect admission command log" end)}' \
        > "$base/admission.json"
    [[ $rc == 0 ]]
}

# Whole-stack racecheck as the union of one run per kernel-name family. A single unfiltered racecheck
# of this case exceeds host memory (48G cgroup OOM, 2026-10-31). One run per family stays under it, and
# racecheck-families-<kv>.txt lists kernel-name substrings that cover every kernel with shared-memory
# access that this exact case launches in that KV mode (racecheck-family-coverage.json, from nsys). The row passes only if every family's process, receipt and summary pass.
stack_racecheck_union() {
    local kv=$1 graph=$2 id="stack-sanitizer/$1/$2/racecheck" passed=true family rc=0
    selected "$id" || return 0
    if [[ -n ${ORDINARY_POLICY_EXPECTATION:-} ]]; then
        fresh_racecheck_dispatch "$kv" "$graph"
        return 0
    fi
    local cases="$OUT/stack-$kv-$graph-racecheck-cases.json" base="$OUT/${id//\//__}"
    local key="${kv}_${graph}" families digest
    families=${RACECHECK_FROZEN_PATHS[$key]:-$(racecheck_families_path "$kv" "$graph")}
    [[ -s $families ]] || { record "$id" 2 false "$families"; return 0; }
    if [[ ${RACECHECK_FROZEN_HASHES[$key]+set} ]]; then
        digest=$(sha256sum "$families"); digest=${digest%% *}
        [[ $digest == "${RACECHECK_FROZEN_HASHES[$key]}" ]] || {
            printf 'racecheck family file changed: %s\n' "$families" >&2
            record "$id" 2 false "$families"; return 0;
        }
    fi
    jq -n --arg kv "$kv" --arg graph "$graph" '[{prompt_tokens:2049,chunk_rows:2048,
        capacity:40960,output_tokens:16,path:"fresh",depth:4,graph:$graph,kv:$kv,
        stop_tokens:[],failure:"none"}]' > "$cases"
    mkdir -p "$base"
    : > "$base/families.jsonl"
    local reuse_var="RACECHECK_REUSE_${kv^^}_${graph^^}" reuse="" strict_reuse=0 reuse_identity=""
    reuse=${!reuse_var:-}
    if [[ -n $reuse && ${CANDIDATE_ENV+set} == set && ${#CANDIDATE_ENV[@]} -gt 0 ]]; then
        if [[ -e $base/reuse-validated.json || -L $base/reuse-validated.json || -e $base/reuse-validation.log || -L $base/reuse-validation.log || -e $base/reuse-validated-after.json || -L $base/reuse-validated-after.json || -e $base/reuse-validation-after.log || -L $base/reuse-validation-after.log ]]; then
            printf 'selector-bound reuse output already exists\n' >&2
            record "$id" 1 false "$base/reuse-validation.log"
            return 0
        fi
        local config_var="RACECHECK_CONFIG_${kv^^}_${graph^^}"
        local manifest_var="RACECHECK_MANIFEST_${kv^^}_${graph^^}" receipts_var="RACECHECK_RECEIPTS_${kv^^}_${graph^^}"
        reuse_identity="$OUT/${id//\//__}__reuse-identity.log"
        run_command "$id/reuse-identity" nvidia-smi -i 0 -q -x
        if [[ $COMMAND_RC != 0 ]]; then
            printf 'selector-bound reuse device identity failed\n' > "$base/reuse-validation.log"
            record "$id" "$COMMAND_RC" false "$base/reuse-validation.log"
            return 0
        fi
        if ! python3 "$here/racecheck-validation/reuse.py" \
            "$reuse" "${!config_var:-}" "${!manifest_var:-}" "${!receipts_var:-}" \
            "$cases" "$OUT/candidate-selectors.json" "$X" "$P" "$ARTIFACT" "$ROOT/inputs/wiki-32k.txt" \
            "$SANITIZER" "${RACECHECK_PROFILER:-}" "${RACECHECK_DISASSEMBLER:-}" "${RACECHECK_REPLAY:-}" \
            "$reuse_identity" "$families" "${BOUNDARY_TARGET_ARITHMETIC:-off}" "$kv" "$graph" "$base/reuse-validated.json" \
            > "$base/reuse-validation.log" 2>&1; then
            printf 'selector-bound reuse admission failed: %s\n' "$reuse" >&2
            record "$id" 1 false "$base/reuse-validation.log"
            return 0
        fi
        strict_reuse=1
    fi
    while read -r family; do
        [[ -n $family ]] || continue
        # "family:skip:count" restricts racecheck to global process launches [skip, skip+count). Sanitizer
        # launch counters count every kernel launch, not only kernel-name matches, so the windows come from
        # an uncapped launch dump of this case (racecheck-family-coverage.json launch_caps).
        local lc=() tag=$family
        if [[ $family == *:*:* ]]; then
            local skip count; IFS=: read -r family skip count <<< "$family"
            lc=(--launch-skip "$skip" --launch-count "$count"); tag="$family-s$skip-c$count"
        elif [[ $family == *:* ]]; then
            lc=(--launch-count "${family##*:}"); tag="${family%%:*}-c${family##*:}"; family=${family%%:*}
        fi
        local fid="$id/$tag" dir="$base/$tag" ok=false
        # Reuse (user decision 2026-10-31): a prior per-family run of this exact case on this exact
        # bundle (racecheck-full.sh) counts when its verdict log, receipt, .done and coverage exist,
        # and the bundle that produced it matches this run's xtask and PTX hashes.
        if [[ $strict_reuse == 1 ]] || { [[ -n $reuse ]] && reused_family_ok "$reuse" "$tag"; }; then
            mkdir -p "$dir"; cp "$reuse/out-$tag/case-0000.json" "$dir/case-0000.json"
            cp "$reuse/$tag.log" "$OUT/${fid//\//__}.log"; cp "$reuse/$tag.coverage" "$base/$tag.coverage"
            cp "$reuse/$tag.command" "$OUT/${fid//\//__}.command"
            cp "$reuse/$tag.coverage.command" "$OUT/${fid//\//__}__coverage.command"
            cp "$reuse/$tag.dump" "$base/$tag.dump"
            local reuse_passed=true
            if [[ $strict_reuse == 1 ]] && ! python3 - "$base/reuse-validated.json" "$tag" \
                "$dir/case-0000.json" "$OUT/${fid//\//__}.log" "$OUT/${fid//\//__}.command" \
                "$OUT/${fid//\//__}__coverage.command" "$base/$tag.dump" "$base/$tag.coverage" <<'PYVERIFY'
import hashlib, json, sys
from pathlib import Path
proof, tag, *paths = sys.argv[1:]
row = json.loads(Path(proof).read_text())['families'][tag]
for key, name in zip(('receipt', 'log', 'race_command', 'coverage_command', 'raw_dump', 'coverage'), paths):
    h = hashlib.sha256()
    with open(name, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    if h.hexdigest() != row[key]: raise SystemExit('reuse copy changed: ' + key)
PYVERIFY
            then
                printf 'selector-bound reuse copy changed: %s\n' "$tag" >&2
                reuse_passed=false
                passed=false
                rc=1
            fi
            jq -nc --arg f "$tag" --arg src "$reuse" --argjson ok "$reuse_passed" --rawfile cov "$base/$tag.coverage" \
                '{family:$f,exit_code:0,passed:$ok,reused_from:$src,
                  instrumented:($cov|split("\n")|map(select(length>0)|split(" ")|{(.[0]):(.[1]|tonumber)})|add)}' \
                >> "$base/families.jsonl"
            continue
        fi
        run_command "$fid" env MESH_SPECIALIZE_CANONICAL_TARGET="${BOUNDARY_TARGET_ARITHMETIC:-off}" \
            "$SANITIZER" --tool racecheck --kernel-name "kns=$family" "${lc[@]}" --error-exitcode 3 "$X" specialize \
            qwen-prefill-boundary-check --artifact "$ARTIFACT" --tokens "@$ROOT/inputs/wiki-32k.txt" \
            --ptx "$P" --device 0 --cases "$cases" --output "$dir"
        if [[ $COMMAND_RC == 0 ]] && case_passed "$dir/case-0000.json" boundary "$cases" &&
            sanitizer_passed racecheck "$OUT/${fid//\//__}.log"; then ok=true; fi
        # Coverage receipt: a launch dump in a separate memcheck run with the same --kernel-name filter.
        # The filter selects launches before any tool runs: on Carrack, kns=norm_wide instrumented the same
        # 152+38 launches under memcheck as under racecheck. The dump's verdict is ignored. The family
        # must have instrumented at least one launch.
        local cov="$base/$tag.coverage"
        if [[ $ok == true ]]; then
            run_command "$fid/coverage" env MESH_SPECIALIZE_CANONICAL_TARGET="${BOUNDARY_TARGET_ARITHMETIC:-off}" \
                "$SANITIZER" --tool memcheck --kernel-name "kns=$family" "${lc[@]}" --dump-kernel-launches \
                --print-limit 0 --show-backtrace no --log-file "$base/$tag.dump" "$X" specialize \
                qwen-prefill-boundary-check --artifact "$ARTIFACT" --tokens "@$ROOT/inputs/wiki-32k.txt" \
                --ptx "$P" --device 0 --cases "$cases" --output "$dir-coverage"
            awk '/^========= Launch #/{inst=($0 !~ /filtered/)} /^=========   Kernel:/{if(inst) n[$3]++}
                END{for(k in n) print k, n[k]}' "$base/$tag.dump" 2>/dev/null | sort > "$cov"
            [[ $COMMAND_RC == 0 && -s $cov ]] || ok=false
        fi
        [[ -f $cov ]] || : > "$cov"
        [[ $ok == true ]] || { passed=false; [[ $COMMAND_RC == 0 ]] && rc=1 || rc=$COMMAND_RC; }
        jq -nc --arg f "$tag" --argjson rc "$COMMAND_RC" --argjson ok "$ok" \
            --rawfile cov "$cov" '{family:$f,exit_code:$rc,passed:$ok,
                instrumented:($cov|split("\n")|map(select(length>0)|split(" ")|{(.[0]):(.[1]|tonumber)})|add)}' \
            >> "$base/families.jsonl"
    done < "$families"
    if ! racecheck_coverage "$kv" "$graph" "$cases" "$base"; then
        passed=false
        [[ $rc != 0 ]] || rc=1
    fi
    if [[ $strict_reuse == 1 ]] && ! python3 "$here/racecheck-validation/reuse.py" \
        "$reuse" "${!config_var:-}" "${!manifest_var:-}" "${!receipts_var:-}" \
        "$cases" "$OUT/candidate-selectors.json" "$X" "$P" "$ARTIFACT" "$ROOT/inputs/wiki-32k.txt" \
        "$SANITIZER" "${RACECHECK_PROFILER:-}" "${RACECHECK_DISASSEMBLER:-}" "${RACECHECK_REPLAY:-}" \
        "$OUT/${id//\//__}__identity.log" "$families" "${BOUNDARY_TARGET_ARITHMETIC:-off}" "$kv" "$graph" \
        "$base/reuse-validated-after.json" > "$base/reuse-validation-after.log" 2>&1; then
        printf 'selector-bound reuse postcheck failed\n' >&2
        passed=false
        [[ $rc != 0 ]] || rc=1
    fi
    if [[ $strict_reuse == 1 ]] && ! cmp -s "$base/reuse-validated.json" "$base/reuse-validated-after.json"; then
        printf 'selector-bound reuse proof changed across admission\n' >&2
        passed=false
        [[ $rc != 0 ]] || rc=1
    fi
    record "$id" "$rc" "$passed" "$base/admission.json"
}

# A reused per-family racecheck result is valid only for this bundle: the directory carries
# bundle.sha256 (xtask and probes.ptx hashes) that must equal this run's.
reused_family_ok() {
    local dir=$1 tag=$2
    [[ -z ${ORDINARY_POLICY_EXPECTATION:-} && -z ${ORDINARY_VERIFY_POLICY_EXPECTATION:-} ]] || return 1
    # Legacy reuse receipts identify only the bundle, not explicit candidate selectors.
    [[ ${CANDIDATE_ENV+set} != set || ${#CANDIDATE_ENV[@]} == 0 ]] || return 1
    [[ -f $dir/$tag.done && -s $dir/$tag.coverage && -f $dir/out-$tag/case-0000.json ]] || return 1
    # Reuse requires authentic original invocations and raw dump, never reconstructed transcripts.
    [[ -s $dir/$tag.command && -s $dir/$tag.coverage.command && -s $dir/$tag.dump ]] || return 1
    grep -q 'RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)' "$dir/$tag.log" || return 1
    [[ -f $dir/bundle.sha256 ]] || return 1
    [[ $(cat "$dir/bundle.sha256") == "$(sha256sum "$X" "$P" | awk '{print $1}' | tr '\n' ' ')" ]]
}

# The receipt failed only on a Run/Skip state or hidden byte mismatch (no harness, capacity or
# request error), so memcheck still observed the full workload.
memcheck_only_identity_drift() {
    jq -e '(.error // "") | test("^(target|draft)/[A-Za-z0-9_.]+: first mismatch byte [0-9]+: [0-9]+ != [0-9]+$")' \
        "$1" >/dev/null 2>&1
}

interleaving() {
    local kv=$1 graph=$2 id="interleaving/$1/$2" passed=false
    selected "$id" || return 0
    local cases="$OUT/interleaving-$kv-$graph-cases.json" dir="$OUT/${id//\//__}"
    jq -n --arg kv "$kv" --arg graph "$graph" '[{prompt_tokens:9,chunk_rows:2048,
        capacity:40960,output_tokens:2,path:"fresh",depth:1,graph:$graph,kv:$kv,
        stop_tokens:[],failure:"none"}]' > "$cases"
    run_command "$id" env MESH_SPECIALIZE_BOUNDARY_INTERLEAVING=on "$X" specialize \
        qwen-prefill-boundary-check --artifact "$ARTIFACT" --tokens "@$ROOT/inputs/wiki-32k.txt" \
        --ptx "$P" --device 0 --cases "$cases" --output "$dir"
    if [[ $COMMAND_RC == 0 ]] && case_passed "$dir/case-0000.json" boundary "$cases" &&
        jq -e --arg graph "$graph" '.interleaving.all_passed == true and
            (.interleaving.observations|length)==24 and
            ([.interleaving.observations[].owner]|unique)==[0,1] and
            ([.interleaving.observations[].rows]|unique)==[1,2,3,4,5] and
            (.interleaving.states|length)==2 and
            (if $graph == "auto" then
                .interleaving.decode_graph.launches > 0 and
                .interleaving.decode_graph.updates > 0 and
                .interleaving.verify_graph.launches > 0 and
                .interleaving.verify_graph.updates > 0 and
                all(.interleaving.verify_graph.launches_by_rows[]; . > 0)
             else .interleaving.decode_graph.mode == "off" and
                .interleaving.verify_graph.mode == "off" end)' "$dir/case-0000.json" >/dev/null; then passed=true; fi
    record "$id" "$COMMAND_RC" "$passed" "$dir/case-0000.json"
}

main() {
    validate_ordinary_policy_expectation
    ROOT=$(cd "${1:?usage: bash run-qualification.sh ROOT}" && pwd)
    [[ ${BOUNDARY_TARGET_ARITHMETIC:-off} == off || ${BOUNDARY_TARGET_ARITHMETIC:-off} == on ]] || {
        printf 'BOUNDARY_TARGET_ARITHMETIC must be off or on\n' >&2; exit 2;
    }
    local here kv graph op tool window key
    here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
    OUT=${EVIDENCE_ROOT:-$ROOT/evidence/qualification-$(date -u +%Y%m%dT%H%M%SZ)-$$}
    [[ $OUT == /* ]] || { printf 'EVIDENCE_ROOT must be absolute\n' >&2; exit 2; }
    mkdir -p "$(dirname "$OUT")"
    mkdir "$OUT" # Refuse overwrite, including a caller-supplied directory.
    : > "$OUT/rows.jsonl"
    inventory > "$OUT/required-rows.txt"
    trap finish EXIT
    if [[ -n ${ROW_IDS:-} ]]; then
        local requested
        while IFS= read -r requested; do
            grep -Fxq "$requested" "$OUT/required-rows.txt" || {
                PRECHECK_ERROR="unknown requested row: $requested"; exit 2;
            }
        done < <(printf '%s' "$ROW_IDS" | tr ',' '\n'; printf '\n')
    fi
    X=${OURS_XTASK:-$ROOT/bundle/xtask}; P=${PTX:-$ROOT/bundle/probes.ptx}
    ARTIFACT=${ARTIFACT:-/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer}
    CONTROL=${SOURCECONTROL_ENV:-$ROOT/sourcecontrol-env.json}
    STREAMS=${QUALITY_STREAMS:-$ROOT/inputs/ppl-slice-streams.json}
    REFS=${NINFER_QUALITY_ROOT:-$ROOT/inputs/ninfer-ppl}
    COMPARATOR=${SCORE_COMPARATOR:-$(cd "$here/../../.." && pwd)/validation/scripts/compare_scores.py}
    SANITIZER=${COMPUTE_SANITIZER:-/usr/local/cuda/bin/compute-sanitizer}
    for key in jq timeout sha256sum flock docker systemctl nvidia-smi python3; do
        command -v "$key" >/dev/null || { PRECHECK_ERROR="missing_required_input: command $key"; exit 2; }
    done
    freeze_candidate_selectors
    freeze_ordinary_policy_expectation
    require_file "$here/rejection-validation/check.sh"
    for key in "$X" "$P" "$ARTIFACT" "$ROOT/inputs/wiki-32k.txt" "$ROOT/inputs/pg19-8k.txt"; do require_file "$key"; done
    [[ -x $X ]] || { PRECHECK_ERROR="missing_required_input: executable xtask"; exit 2; }
    if phase_selected sanitizer || phase_selected stack-sanitizer; then
        require_file "$SANITIZER"
        [[ -x $SANITIZER ]] || { PRECHECK_ERROR="missing_required_input: executable sanitizer"; exit 2; }
    fi
    if phase_selected quality; then precheck_quality; fi
    if phase_selected generation; then
        precheck_control
        require_file "$ROOT/inputs/story-128.txt"
        require_file "$ROOT/inputs/pg19-512.txt"
    fi
    sha256sum "$X" "$P" "$ARTIFACT" "$here/run-qualification.sh" "$here/fresh_racecheck.sh" "$here/rejection-validation/check.sh" \
        "$ROOT/inputs/wiki-32k.txt" "$ROOT/inputs/pg19-8k.txt" \
        "$OUT/candidate-selectors.json" "$OUT/candidate-selector-provenance.json" > "$OUT/inputs.sha256"
    sha256sum "$OUT/ordinary-verify-policy-expectation.json" >> "$OUT/inputs.sha256"
    fresh_racecheck_freeze
    if [[ -n ${CANDIDATE_SELECTORS:-} ]]; then
        sha256sum "$OUT/candidate-selectors.input.json" >> "$OUT/inputs.sha256"
    fi
    # edge_cases reads the short-EOS manifest even in a bounded selection.
    require_file "$ROOT/inputs/short-eos-fixtures/manifest.json"
    require_file "$ROOT/inputs/short-eos-fixtures/ok.txt"
    sha256sum "$ROOT/inputs/short-eos-fixtures/manifest.json" \
        "$ROOT/inputs/short-eos-fixtures/ok.txt" >> "$OUT/inputs.sha256"
    if phase_selected stack-sanitizer; then
        racecheck_family_inputs
        sha256sum "$here/racecheck-family-coverage.json" >> "$OUT/inputs.sha256"
    fi
    if phase_selected quality; then
        sha256sum "$CONTROL" "$STREAMS" "$COMPARATOR" "$here/score-dispatch.jq" >> "$OUT/inputs.sha256"
        for kv in bf16 fp8; do for window in 512 4096 8192; do
            sha256sum "$REFS/ppl-$kv-c$window-s$((window/2))/report.json" >> "$OUT/inputs.sha256"
        done; done
    fi
    if phase_selected generation; then
        sha256sum "$CONTROL" "$ROOT/inputs/story-128.txt" "$ROOT/inputs/pg19-512.txt" >> "$OUT/inputs.sha256"
    fi
    export TMPDIR="$ROOT/tmp/qualification"
    export TMP="$TMPDIR" TEMP="$TMPDIR" CUDA_CACHE_PATH="$TMPDIR/cuda" XDG_CACHE_HOME="$TMPDIR/cache"
    export PYTHONPYCACHEPREFIX="$TMPDIR/python" PYTHONDONTWRITEBYTECODE=1
    mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
    exec 9>/tmp/mesh-specialize-gpu0.lock
    flock -w "${GPU_LOCK_WAIT:-0}" 9 || { PRECHECK_ERROR="GPU lock busy"; exit 2; }
    OBSERVED=1
    snapshot_environment before || { PRECHECK_ERROR="service/container precheck failed"; exit 2; }
    local free
    free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
    [[ $free =~ ^[[:space:]]*[0-9]+[[:space:]]*$ && $free -ge 30000 ]] || {
        nvidia-smi -i 0 --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader;
        PRECHECK_ERROR="GPU requires >=30000 MiB free"; exit 2;
    }
    clear_specialize_environment
    export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_STREAM_MAX_ROWS=2048
    env | LC_ALL=C sort | grep -E '^(MESH_SPECIALIZE_|CUDA_VISIBLE_DEVICES=)' > "$OUT/environment.txt"
    while read -r op; do
        run_operator "$op"
        for tool in memcheck synccheck racecheck; do run_operator "$op" "$tool"; done
    done < <(operators)
    for kv in bf16 fp8; do
        export MESH_SPECIALIZE_KV_DTYPE="$kv"
        for graph in off auto; do
            export MESH_SPECIALIZE_DECODE_GRAPH="$graph" MESH_SPECIALIZE_VERIFY_GRAPH="$graph"
            interleaving "$kv" "$graph"
            boundary_cases "$kv" "$graph"
            edge_cases "$kv" "$graph"
            for tool in memcheck synccheck racecheck; do stack_safety "$kv" "$graph" "$tool"; done
        done
        unset MESH_SPECIALIZE_DECODE_GRAPH MESH_SPECIALIZE_VERIFY_GRAPH
        for window in 512 4096 8192; do quality "$kv" "$window"; done
        for op in story-128 pg19-512; do generation "$kv" "$op"; done
    done
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then main "$@"; fi
