#!/usr/bin/env bash
# Real no-selector default identity proof; existing explicit-selector launcher is unchanged.
set -euo pipefail
[[ $# == 4 && $1 == /* && $2 == /* && $3 == /* && $4 == /* ]] || exit 2
RT=$(realpath -e "$1"); X=$(realpath -e "$2"); P=$(realpath -e "$3")
E=$(realpath -e "${RUNNER_E:?absolute reviewed runner overlay required}")
SCRIPT=$(realpath -e "${BASH_SOURCE[0]}")
SUPERVISOR=$(realpath -e "$(dirname "$SCRIPT")/native-command-supervisor.py")
KV=${IDENTITY_KV:-bf16}; GRAPH=${IDENTITY_GRAPH:-off}
[[ $KV == bf16 || $KV == fp8 ]]; [[ $GRAPH == off || $GRAPH == auto ]]
PARENT=$(realpath -e "$(dirname "$4")"); NAME=$(basename "$4")
[[ $PARENT == "$RT/evidence" && $NAME != . && $NAME != .. && $4 != */ ]] || exit 2
OUT="$PARENT/$NAME"; [[ ! -e $OUT && ! -L $OUT ]] || exit 2
MODEL=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
PROMPT="$RT/inputs/wiki-32k.txt"
INPUTS=("$SCRIPT" "$SUPERVISOR" "$X" "$P" "$MODEL" "$PROMPT" "$E/run-qualification.sh")
for f in "${INPUTS[@]}"; do [[ -f $f && -s $f && -r $f ]] || exit 2; done
[[ -x $X ]]
# shellcheck source=/dev/null
source "$E/run-qualification.sh"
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
flock -n -x 9 || { echo 'GPU lock busy' >&2; exit 2; }
umask 077; mkdir "$OUT" "$OUT/tmp" "$OUT/cuda" "$OUT/cache"
observed=0
ACTIVE_PID=; ACTIVE_READY=0; ACTIVE_GROUP=; ACTIVE_GROUP_UNCERTAIN=0; ACTIVE_TAG=; LAST_COMMAND_RC=0
finish() {
    local rc=$? post=0 item
    trap - EXIT HUP INT TERM
    if [[ -n $ACTIVE_PID ]]; then stop_active TERM || post=1; fi
    if (( ACTIVE_GROUP_UNCERTAIN == 1 )); then
        printf 'owned command group did not retire synchronously: %s; caches retained\n' "$ACTIVE_GROUP" > "$OUT/cleanup-blocked.txt"
        post=1
    fi
    if [[ ! -f $OUT/interrupted.exit-code ]] && (( LAST_COMMAND_RC != 0 )); then rc=$LAST_COMMAND_RC; fi
    if [[ $observed == 1 ]]; then
        snapshot_environment after > "$OUT/snapshot-after.log" 2>&1 || post=1
        for item in services containers comfy; do cmp -s "$OUT/$item-before.txt" "$OUT/$item-after.txt" || post=1; done
    fi
    sha256sum -c "$OUT/inputs.sha256" > "$OUT/input-recheck.log" 2>&1 || post=1
    printf '%s\n' "$post" > "$OUT/postcheck.exit-code"
    if (( rc == 0 && post != 0 )); then rc=2; fi
    printf '%s\n' "$rc" > "$OUT/runner.exit-code"
    exit "$rc"
}
trap finish EXIT
trap 'trap "" HUP INT TERM; stop_active HUP; printf "129\\n" > "$OUT/interrupted.exit-code"; exit 129' HUP
trap 'trap "" HUP INT TERM; stop_active INT; printf "130\\n" > "$OUT/interrupted.exit-code"; exit 130' INT
trap 'trap "" HUP INT TERM; stop_active TERM; printf "143\\n" > "$OUT/interrupted.exit-code"; exit 143' TERM
sha256sum "${INPUTS[@]}" > "$OUT/inputs.sha256"
clear_specialize_environment
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_STREAM_MAX_ROWS=2048
export MESH_SPECIALIZE_KV_DTYPE="$KV" MESH_SPECIALIZE_DECODE_GRAPH="$GRAPH" MESH_SPECIALIZE_VERIFY_GRAPH="$GRAPH"
export MESH_SPECIALIZE_CANONICAL_TARGET=off MESH_SPECIALIZE_BOUNDARY_VERIFY_DIAGNOSTIC=on
export TMPDIR="$OUT/tmp" TMP="$OUT/tmp" TEMP="$OUT/tmp" CUDA_CACHE_PATH="$OUT/cuda" XDG_CACHE_HOME="$OUT/cache"
export NODE_COMPILE_CACHE="$OUT/cache/node" BUN_RUNTIME_TRANSPILER_CACHE_PATH="$OUT/cache/bun"
for key in MESH_SPECIALIZE_GDN_CANONICAL_INPUT MESH_SPECIALIZE_GDN_CANONICAL_OUTPUT MESH_SPECIALIZE_GDN_VERIFY_MLP MESH_SPECIALIZE_GDN_VERIFY_ATTENTION; do
    [[ ! -v $key ]] || exit 2
done
env | LC_ALL=C sort | grep -E '^(MESH_SPECIALIZE_|CUDA_VISIBLE_DEVICES=|TMPDIR=|TMP=|TEMP=|CUDA_CACHE_PATH=|XDG_CACHE_HOME=|NODE_COMPILE_CACHE=|BUN_RUNTIME_TRANSPILER_CACHE_PATH=)' > "$OUT/environment.txt"
jq -n --arg kv "$KV" --arg graph "$GRAPH" '[{prompt_tokens:2047,chunk_rows:2048,capacity:40960,output_tokens:16,path:"fresh",depth:4,graph:$graph,kv:$kv,stop_tokens:[],failure:"none"}]' > "$OUT/case.json"
sha256sum "$OUT/case.json" >> "$OUT/inputs.sha256"
observed=1; snapshot_environment before > "$OUT/snapshot-before.log" 2>&1
[[ $(<"$OUT/comfy-before.txt") == false ]]
unset ROW_TIMEOUT CANDIDATE_ENV
run_command default-policy-identity "$X" specialize qwen-prefill-boundary-check \
    --artifact "$MODEL" --tokens "@$PROMPT" --ptx "$P" --device 0 \
    --cases "$OUT/case.json" --output "$OUT/native"
printf '%s\n' "$COMMAND_RC" > "$OUT/native.exit-code"
[[ $COMMAND_RC == 0 ]] || exit "$COMMAND_RC"
REPORT="$OUT/native/case-0000.json"
case_passed "$REPORT" boundary "$OUT/case.json"
jq -e '
    def diagnostics:
        (.rounds|length)>0 and (.verify_comparisons|length)>0 and
        ([.verify_comparisons[].round]==[.rounds|to_entries[]|select(.value.proposals>0)|.key]) and
        all(.verify_comparisons[];
            has("full_state_mismatch") and .full_state_mismatch==null and
            has("accepted_state_mismatch") and .accepted_state_mismatch==null and
            (.inputs|length)>0 and (.serial_ids|length)==(.inputs|length) and .serial_ids==.batched_ids);
    .all_passed==true and has("error") and .error==null and
    all(.run.continuation,.skip.continuation;
        diagnostics and .ordinary_ids==.speculative_ids and (.ordinary_ids|length)==16) and
    .run.continuation.ordinary_ids==.skip.continuation.ordinary_ids and
    .execution.canonical_target.enabled==false and
    .execution.gdn_fusion_schedule.canonical_input.ordinary_verify_policy=={
        schema:"ordinary-verify-policy-v1",selection:"ordinary-exact",source:"binary-default",
        effective:{input:true,output:true,mlp:true,attention:true}}
' "$REPORT" > "$OUT/strict-validation.log"
if [[ $KV == bf16 ]]; then
    jq -e '.run.continuation.ordinary_ids[14]==20438 and .skip.continuation.ordinary_ids[14]==20438' "$REPORT" > "$OUT/frozen-control-token-validation.log"
fi
sha256sum "$REPORT" > "$OUT/native-report.sha256"
printf 'DEFAULT_POLICY_IDENTITY_PASS kv=%s graph=%s\n' "$KV" "$GRAPH"
