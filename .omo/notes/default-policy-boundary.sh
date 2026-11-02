#!/usr/bin/env bash
# Fresh binary-default ordinary-exact boundary partitions; not 406-row qualification.
set -euo pipefail

[[ $# == 4 ]] || {
    printf 'usage: RUNNER_E=ABS_OVERLAY bash %s RT ABS_XTASK ABS_PTX NEW_ABS_OUT\n' "$0" >&2
    exit 2
}
[[ $1 == /* && $2 == /* && $3 == /* && $4 == /* ]] || {
    printf 'all arguments must be absolute paths\n' >&2; exit 2;
}
case ${BOUNDARY_KV-all} in
    all) kvs=(bf16 fp8) ;;
    bf16|fp8) kvs=("$BOUNDARY_KV") ;;
    *) echo 'BOUNDARY_KV must be bf16, fp8, or all' >&2; exit 2 ;;
esac
case ${BOUNDARY_GRAPH-all} in
    all) graphs=(off auto) ;;
    off|auto) graphs=("$BOUNDARY_GRAPH") ;;
    *) echo 'BOUNDARY_GRAPH must be off, auto, or all' >&2; exit 2 ;;
esac
expected_cases=$((56 * ${#kvs[@]} * ${#graphs[@]}))
E=${RUNNER_E:?separate reviewed runner overlay required}
[[ $E == /* ]] || { printf 'RUNNER_E must be absolute\n' >&2; exit 2; }
RT=$(realpath -e "$1")
X=$(realpath -e "$2")
P=$(realpath -e "$3")
E=$(realpath -e "$E")
SCRIPT=$(realpath -e "${BASH_SOURCE[0]}")
SUPERVISOR=$(realpath -e "$(dirname "$SCRIPT")/native-command-supervisor.py")
EVIDENCE=$(realpath -e "$RT/evidence")
PARENT=$(realpath -e "$(dirname "$4")")
NAME=$(basename "$4")
[[ $4 != */ && $NAME != . && $NAME != .. ]] || {
    printf 'invalid output path\n' >&2; exit 2;
}
[[ $PARENT == "$EVIDENCE" || $PARENT == "$EVIDENCE/"* ]] || {
    printf 'output must be under RT/evidence\n' >&2; exit 2;
}
OUT="$PARENT/$NAME"
[[ ! -e $OUT && ! -L $OUT ]] || {
    printf 'output already exists: %s\n' "$OUT" >&2; exit 2;
}
[[ $E != "$RT" && $E != "$EVIDENCE" && $E != "$EVIDENCE/"* ]] || {
    printf 'RUNNER_E must be a separate reviewed overlay\n' >&2; exit 2;
}
ARTIFACT=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
PROMPT="$RT/inputs/wiki-32k.txt"
RUNNER="$E/run-qualification.sh"
for input in "$X" "$P" "$ARTIFACT" "$PROMPT" "$RUNNER" "$SCRIPT"; do
    [[ -f $input && -r $input && -s $input ]] || {
        printf 'missing required input: %s\n' "$input" >&2; exit 2;
    }
done
[[ -x $X ]] || { printf 'xtask is not executable: %s\n' "$X" >&2; exit 2; }

# The caller supplies a separately reviewed overlay, sourced for its helpers.
# shellcheck source=/dev/null
source "$RUNNER"
for helper in snapshot_environment clear_specialize_environment run_command case_passed; do
    declare -F "$helper" >/dev/null || {
        printf 'runner missing helper: %s\n' "$helper" >&2; exit 2;
    }
done
# This overrides only the reviewed launcher's command helper; no selector injection.
run_command() {
    local id=$1 rc=0; shift
    local stem=${id//\//__}
    printf '%q ' "$@" > "$OUT/$stem.command"; printf '\n' >> "$OUT/$stem.command"
    ACTIVE_TAG=$stem
    LAST_COMMAND_RC=2
    # Wait for the new session leader to confirm setsid before launching work.
    local ready="$OUT/$stem.session-ready" acknowledged="$OUT/$stem.parent-ready"
    mkfifo "$ready" "$acknowledged"
    exec 8<>"$ready"
    exec 7<>"$acknowledged"
    python3 "$SUPERVISOR" 7200 "$@" > "$OUT/$stem.log" 2>&1 &
    ACTIVE_PID=$!
    local ready_byte
    if ! IFS= read -r -N 1 -t 15 -u 8 ready_byte || [[ $ready_byte != R ]]; then
        exec 8>&- 7>&-; rm -f "$ready" "$acknowledged"
        printf 'session setup failed\n' >&2
        stop_active TERM
        COMMAND_RC=2
        return 0
    fi
    ACTIVE_READY=1
    # Native execution cannot start until this parent owns the session's group.
    printf 'G' >&7
    exec 8>&- 7>&-; rm -f "$ready" "$acknowledged"
    wait "$ACTIVE_PID" || rc=$?
    printf '%s\n' "$rc" > "$OUT/$stem.exit-code"
    COMMAND_RC=$rc
    if kill -0 -- "-$ACTIVE_PID" 2>/dev/null; then
        printf 'command group remains after leader exit\n' > "$OUT/$stem.group-error"
        ACTIVE_GROUP=$ACTIVE_PID
        kill -KILL -- "-$ACTIVE_GROUP" 2>/dev/null || :
        ACTIVE_GROUP_UNCERTAIN=1
        COMMAND_RC=2
    fi
    ACTIVE_PID=; ACTIVE_READY=0
    LAST_COMMAND_RC=$COMMAND_RC
    sha256sum "$OUT/$stem.log" "$OUT/$stem.command" > "$OUT/$stem.sha256"
    printf 'QUALIFICATION_ROW id=%s exit=%s\n' "$id" "$COMMAND_RC"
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
    printf '%s\n' "$child_rc" > "$OUT/$ACTIVE_TAG.exit-code"
    if (( ACTIVE_READY == 1 && child_rc != 137 )); then ACTIVE_GROUP=$ACTIVE_PID; ACTIVE_GROUP_UNCERTAIN=1; fi
    ACTIVE_PID=; ACTIVE_READY=0
}

exec 9>/tmp/mesh-specialize-gpu0.lock
flock -n -x 9 || { printf 'GPU lock busy; no diagnostic launched\n' >&2; exit 2; }
umask 077
mkdir "$OUT"
observed=0
inputs_ready=0
first_native_rc=0
ACTIVE_PID=; ACTIVE_READY=0; ACTIVE_GROUP=; ACTIVE_GROUP_UNCERTAIN=0; ACTIVE_TAG=; LAST_COMMAND_RC=0
finish_boundary() {
    local rc=$? post=0 item
    trap - EXIT INT TERM HUP
    if [[ -n $ACTIVE_PID ]]; then stop_active TERM || post=1; fi
    if (( ACTIVE_GROUP_UNCERTAIN == 1 )); then
        printf 'owned command group did not retire synchronously: %s; caches retained\n' "$ACTIVE_GROUP" > "$OUT/cleanup-blocked.txt"
        post=1
    fi
    if [[ ! -f $OUT/interrupted.exit-code ]] && (( LAST_COMMAND_RC != 0 )); then rc=$LAST_COMMAND_RC; fi
    if [[ $observed == 1 ]]; then
        snapshot_environment after > "$OUT/snapshot-after.log" 2>&1 || post=1
        for item in services containers comfy; do
            cmp -s "$OUT/$item-before.txt" "$OUT/$item-after.txt" || post=1
        done
        nvidia-smi -i 0 -q -x > "$OUT/gpu-after.xml" 2>&1 || post=1
        python3 - "$OUT/gpu-before.xml" "$OUT/gpu-after.xml" <<'PYGPU' || post=1
import sys, xml.etree.ElementTree as ET
def identity(path):
    root = ET.parse(path).getroot(); gpu = root.findall('gpu')
    if len(gpu) != 1: raise ValueError('expected one GPU')
    values = (root.findtext('driver_version'), root.findtext('cuda_version'), gpu[0].findtext('uuid'), gpu[0].findtext('product_architecture'))
    if not all(values): raise ValueError('incomplete GPU identity')
    return values
if identity(sys.argv[1]) != identity(sys.argv[2]): raise SystemExit('GPU identity changed')
PYGPU
    fi
    if [[ $inputs_ready == 1 ]]; then
        sha256sum -c "$OUT/inputs.sha256" > "$OUT/input-recheck.log" 2>&1 || post=1
    fi
    if (( rc == 0 && first_native_rc != 0 )); then
        rc=$first_native_rc
    elif (( post != 0 && rc == 0 )); then
        rc=2
    fi
    printf '%s\n' "$post" > "$OUT/postcheck.exit-code" || rc=2
    printf '%s\n' "$rc" > "$OUT/runner.exit-code" || rc=2
    # Include final status receipts, but not the inventory itself.
    if ! (
        cd "$OUT"
        find . -type f ! -path './evidence.sha256' \
            ! -path './tmp/*' ! -path './cuda/*' ! -path './cache/*' \
            -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum
    ) > "$OUT/evidence.sha256"; then
        printf 'evidence inventory failed\n' >&2
        rm -f "$OUT/evidence.sha256"
        if (( rc == 0 )); then rc=2; fi
        printf '%s\n' "$rc" > "$OUT/runner.exit-code"
    fi
    exit "$rc"
}
trap finish_boundary EXIT
trap 'trap "" HUP INT TERM; stop_active TERM; printf "143\\n" > "$OUT/interrupted.exit-code"; exit 143' TERM
trap 'trap "" HUP INT TERM; stop_active INT; printf "130\\n" > "$OUT/interrupted.exit-code"; exit 130' INT
trap 'trap "" HUP INT TERM; stop_active HUP; printf "129\\n" > "$OUT/interrupted.exit-code"; exit 129' HUP

mkdir "$OUT/tmp" "$OUT/cuda" "$OUT/cache"
sha256sum "$X" "$P" "$ARTIFACT" "$PROMPT" "$RUNNER" "$SCRIPT" "$SUPERVISOR" > "$OUT/inputs.sha256"
inputs_ready=1
clear_specialize_environment
for key in MESH_SPECIALIZE_GDN_CANONICAL_INPUT MESH_SPECIALIZE_GDN_CANONICAL_OUTPUT MESH_SPECIALIZE_GDN_VERIFY_MLP MESH_SPECIALIZE_GDN_VERIFY_ATTENTION; do
    [[ ! ${!key+x} ]] || { printf 'default selector unexpectedly set: %s\n' "$key" >&2; exit 2; }
done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_STREAM_MAX_ROWS=2048
export MESH_SPECIALIZE_CANONICAL_TARGET=off MESH_SPECIALIZE_BOUNDARY_VERIFY_DIAGNOSTIC=on
export TMPDIR="$OUT/tmp" CUDA_CACHE_PATH="$OUT/cuda" XDG_CACHE_HOME="$OUT/cache"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export NODE_COMPILE_CACHE="$OUT/cache/node" BUN_RUNTIME_TRANSPILER_CACHE_PATH="$OUT/cache/bun"
unset ROW_TIMEOUT CANDIDATE_ENV
observed=1
snapshot_environment before > "$OUT/snapshot-before.log" 2>&1
[[ $(<"$OUT/comfy-before.txt") == false ]] || { echo 'comfyui-mcp must be stopped' >&2; exit 2; }
nvidia-smi -i 0 -q -x > "$OUT/gpu-before.xml"
: > "$OUT/rows.jsonl"
overall=0

for kv in "${kvs[@]}"; do
    for graph in "${graphs[@]}"; do
        export MESH_SPECIALIZE_KV_DTYPE="$kv" MESH_SPECIALIZE_DECODE_GRAPH="$graph" MESH_SPECIALIZE_VERIFY_GRAPH="$graph"
        stem="boundary-$kv-$graph"
        generated="$OUT/$stem.cases.json"
        expected="$OUT/$stem.expected.json"
        dest="$OUT/$stem"
        env | LC_ALL=C sort | grep -E '^(MESH_SPECIALIZE_|CUDA_VISIBLE_DEVICES=|TMPDIR=|TMP=|TEMP=|CUDA_CACHE_PATH=|XDG_CACHE_HOME=|NODE_COMPILE_CACHE=|BUN_RUNTIME_TRANSPILER_CACHE_PATH=)' \
            > "$OUT/$stem.environment.txt"
        jq -n --arg kv "$kv" --arg graph "$graph" '[
            ["fresh","retained","fused","retained_fused"][] as $path |
            [1,2047,2048,2049,4096,8192,32767][] as $n | [1,4][] as $d |
            {prompt_tokens:$n,chunk_rows:2048,capacity:40960,
             output_tokens:(if $n>=8192 then 256 else 16 end),path:$path,depth:$d,
             graph:$graph,kv:$kv,stop_tokens:[],failure:"none"}]' > "$expected"

        run_command "generate/$kv/$graph" "$X" specialize qwen-prefill-boundary-check \
            cases "$kv" "$graph" --output "$generated"
        generator_rc=$COMMAND_RC
        printf '%s\n' "$generator_rc" > "$OUT/$stem.generator-exit-code.txt"
        if (( generator_rc != 0 && first_native_rc == 0 )); then first_native_rc=$generator_rc; fi
        inventory_ok=false
        if (( generator_rc == 0 )) && jq -e -s 'length == 2 and .[0] == .[1] and (.[0] | length) == 56' \
            "$generated" "$expected" >/dev/null; then
            inventory_ok=true
        fi
        partition_rc=-1
        if [[ $inventory_ok == true ]]; then
            # One process per partition, using the reviewed helper's 7200s bound.
            run_command "boundary/$kv/$graph" "$X" specialize qwen-prefill-boundary-check \
                --artifact "$ARTIFACT" --tokens "@$PROMPT" --ptx "$P" --device 0 \
                --cases "$generated" --output "$dest"
            partition_rc=$COMMAND_RC
            if (( partition_rc != 0 && first_native_rc == 0 )); then first_native_rc=$partition_rc; fi
        fi
        printf '%s\n' "$partition_rc" > "$OUT/$stem.exit-code.txt"
        summary_ok=false
        if [[ -f $dest/summary.json ]] &&
            jq -e '.all_passed == true and .cases == 56' "$dest/summary.json" >/dev/null; then
            summary_ok=true
        fi

        for (( index=0; index<56; index++ )); do
            printf -v number '%04d' "$index"
            input="$OUT/$stem-case-$number.json"
            report="$dest/case-$number.json"
            jq --argjson i "$index" '[.[$i]]' "$expected" > "$input"
            passed=false
            if [[ $inventory_ok == true && $summary_ok == true && $partition_rc == 0 && -f $report ]] &&
                case_passed "$report" boundary "$input" &&
                jq -e --argjson index "$index" --arg kv "$kv" '
                    def diagnostics:
                        (.rounds | type) == "array" and
                        (.verify_comparisons | type) == "array" and
                        (.rounds | length) > 0 and
                        all(.rounds[]; (.proposals | type) == "number" and .proposals >= 0 and .proposals == (.proposals | floor)) and
                        (.verify_comparisons | length) > 0 and
                        ([.verify_comparisons[].round] == [.rounds | to_entries[] | select(.value.proposals > 0) | .key]) and
                        all(.verify_comparisons[];
                            has("full_state_mismatch") and .full_state_mismatch == null and
                            has("accepted_state_mismatch") and .accepted_state_mismatch == null and
                            (.inputs | type) == "array" and (.inputs | length) > 0 and
                            (.serial_ids | type) == "array" and
                            (.batched_ids | type) == "array" and
                            (.serial_ids | length) == (.inputs | length) and
                            .serial_ids == .batched_ids);
                    .run.continuation as $run | .skip.continuation as $skip |
                    .error == null and .execution.canonical_target.enabled == false and
                    .execution.gdn_fusion_schedule.canonical_input.ordinary_verify_policy == {
                        schema:"ordinary-verify-policy-v1",selection:"ordinary-exact",source:"binary-default",
                        effective:{input:true,output:true,mlp:true,attention:true}} and
                    (if $kv == "bf16" and $index == 3 then $run.ordinary_ids[14] == 20438 else true end) and
                    ($run | diagnostics) and ($skip | diagnostics) and
                    $run.ordinary_ids == $run.speculative_ids and
                    $skip.ordinary_ids == $skip.speculative_ids and
                    $run.speculative_ids == $skip.speculative_ids
                ' "$report" >/dev/null; then
                passed=true
            else
                overall=1
            fi
            jq -nc --arg kv "$kv" --arg graph "$graph" --argjson index "$index" \
                --arg input "$input" --arg report "$report" --argjson passed "$passed" \
                --argjson partition_rc "$partition_rc" \
                '{kv:$kv,graph:$graph,index:$index,input:$input,report:$report,
                  passed:$passed,partition_exit_code:$partition_rc}' >> "$OUT/rows.jsonl"
        done
    done
done

jq -s --argjson rc "$first_native_rc" --argjson expected "$expected_cases" \
    --arg selected_kv "${BOUNDARY_KV-all}" --arg selected_graph "${BOUNDARY_GRAPH-all}" '
    {scope:"fresh binary-default ordinary-exact selected boundary partitions only; not 406-row qualification",
     selected_kv:$selected_kv,selected_graph:$selected_graph,expected_cases:$expected,
     cases:length,passed_count:map(select(.passed == true))|length,
     first_native_exit_code:$rc,
     all_passed:(length == $expected and all(.[]; .passed == true) and $rc == 0)}
' "$OUT/rows.jsonl" > "$OUT/summary.json"
if ! jq -e '.all_passed == true' "$OUT/summary.json" >/dev/null; then overall=1; fi
if (( first_native_rc != 0 )); then exit "$first_native_rc"; fi
if (( overall != 0 )); then exit 1; fi
finish_boundary
