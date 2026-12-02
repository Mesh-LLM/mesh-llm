#!/usr/bin/env bash
# One native identity diagnostic, not a waiver or full qualification.
set -euo pipefail

[[ $# == 4 ]] || {
    printf 'usage: RUNNER_E=ABS_OVERLAY IDENTITY_CANONICAL=off|on bash %s RT ABS_XTASK ABS_PTX NEW_ABS_OUT\n' "$0" >&2
    exit 2
}
[[ $1 == /* && $2 == /* && $3 == /* && $4 == /* ]] || {
    printf 'all arguments must be absolute paths\n' >&2
    exit 2
}
E=${RUNNER_E:?separate reviewed runner overlay required}
[[ $E == /* ]] || { printf 'RUNNER_E must be absolute\n' >&2; exit 2; }
canonical=${IDENTITY_CANONICAL:-off}
case "$canonical" in
    off|on) ;;
    *) printf 'IDENTITY_CANONICAL must be off or on\n' >&2; exit 2 ;;
esac
identity_kv=${IDENTITY_KV:-bf16}
case "$identity_kv" in
    bf16|fp8) ;;
    *) printf 'IDENTITY_KV must be bf16 or fp8\n' >&2; exit 2 ;;
esac
identity_graph=${IDENTITY_GRAPH:-off}
case "$identity_graph" in
    off|auto) ;;
    *) printf 'IDENTITY_GRAPH must be off or auto\n' >&2; exit 2 ;;
esac
gdn_canonical_input=${IDENTITY_GDN_CANONICAL_INPUT:-off}
case "$gdn_canonical_input" in
    off|on) ;;
    *) printf 'IDENTITY_GDN_CANONICAL_INPUT must be off or on\n' >&2; exit 2 ;;
esac
gdn_canonical_output=${IDENTITY_GDN_CANONICAL_OUTPUT:-off}
case "$gdn_canonical_output" in
    off|on) ;;
    *) printf 'IDENTITY_GDN_CANONICAL_OUTPUT must be off or on\n' >&2; exit 2 ;;
esac
[[ $gdn_canonical_output != on || $gdn_canonical_input == on ]] || {
    printf 'IDENTITY_GDN_CANONICAL_OUTPUT=on requires IDENTITY_GDN_CANONICAL_INPUT=on\n' >&2
    exit 2
}
gdn_layer0_mlp=${IDENTITY_GDN_LAYER0_MLP:-off}
case "$gdn_layer0_mlp" in
    off|on) ;;
    *) printf 'IDENTITY_GDN_LAYER0_MLP must be off or on\n' >&2; exit 2 ;;
esac
[[ $gdn_layer0_mlp != on || $gdn_canonical_input == on ]] || {
    printf 'IDENTITY_GDN_LAYER0_MLP=on requires IDENTITY_GDN_CANONICAL_INPUT=on\n' >&2
    exit 2
}
gdn_verify_mlp=${IDENTITY_GDN_VERIFY_MLP:-off}
case "$gdn_verify_mlp" in
    off|on) ;;
    *) printf 'IDENTITY_GDN_VERIFY_MLP must be off or on\n' >&2; exit 2 ;;
esac
[[ $gdn_verify_mlp != on || ( $gdn_canonical_input == on && $gdn_canonical_output == on ) ]] || {
    printf 'IDENTITY_GDN_VERIFY_MLP=on requires canonical input and output on\n' >&2
    exit 2
}
shared_swiglu=${IDENTITY_SHARED_SWIGLU:-off}
case "$shared_swiglu" in
    off|on) ;;
    *) printf 'IDENTITY_SHARED_SWIGLU must be off or on\n' >&2; exit 2 ;;
esac
[[ $shared_swiglu != on || ( $gdn_canonical_input == on && $gdn_canonical_output == on && $gdn_verify_mlp == on && $canonical == off ) ]] || {
    printf 'IDENTITY_SHARED_SWIGLU=on requires canonical input, output, and verify MLP on, with global canonical off\n' >&2
    exit 2
}
gdn_verify_attention=${IDENTITY_GDN_VERIFY_ATTENTION:-off}
case "$gdn_verify_attention" in
    off|on) ;;
    *) printf 'IDENTITY_GDN_VERIFY_ATTENTION must be off or on\n' >&2; exit 2 ;;
esac
[[ $gdn_verify_attention != on || ( $gdn_canonical_input == on && $gdn_canonical_output == on && $gdn_verify_mlp == on ) ]] || {
    printf 'IDENTITY_GDN_VERIFY_ATTENTION=on requires canonical input, output, and verify MLP on\n' >&2
    exit 2
}

RT=$(realpath -e "$1")
X=$(realpath -e "$2")
P=$(realpath -e "$3")
E=$(realpath -e "$E")
SCRIPT=$(realpath -e "${BASH_SOURCE[0]}")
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
for helper in snapshot_environment clear_specialize_environment run_command; do
    declare -F "$helper" >/dev/null || {
        printf 'runner missing helper: %s\n' "$helper" >&2; exit 2;
    }
done
# Never start a waiter behind another GPU user.
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -n -x 9 || { printf 'GPU lock busy; no diagnostic launched\n' >&2; exit 2; }
umask 077
mkdir "$OUT"
observed=0
inputs_ready=0
unset COMMAND_RC
finish() {
    local rc=$? post=0 item
    trap - EXIT INT TERM HUP
    # The reviewed helper sets COMMAND_RC to the timeout-wrapped command status.
    # Save it even if the helper subsequently fails while writing its hashes.
    if [[ ${COMMAND_RC+x} ]]; then
        printf '%s\n' "$COMMAND_RC" > "$OUT/exit-code.txt" || rc=2
        if (( COMMAND_RC != 0 && rc == 0 )); then rc=$COMMAND_RC; fi
    fi
    if [[ $observed == 1 ]]; then
        snapshot_environment after > "$OUT/snapshot-after.log" 2>&1 || post=1
        for item in services containers comfy; do
            cmp -s "$OUT/$item-before.txt" "$OUT/$item-after.txt" || post=1
        done
    fi
    if [[ $inputs_ready == 1 ]]; then
        sha256sum -c "$OUT/inputs.sha256" > "$OUT/input-recheck.log" 2>&1 || post=1
    fi
    printf '%s\n' "$post" > "$OUT/postcheck.exit-code" || rc=2
    if (( post != 0 && rc == 0 )); then rc=2; fi
    printf '%s\n' "$rc" > "$OUT/runner.exit-code" || rc=2
    exit "$rc"
}
trap finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
trap 'exit 129' HUP

jq -n --arg kv "$identity_kv" --arg graph "$identity_graph" \
    '[{prompt_tokens:2047,chunk_rows:2048,capacity:40960,output_tokens:16,
    path:"fresh",depth:4,graph:$graph,kv:$kv,stop_tokens:[],failure:"none"}]' > "$OUT/case.json"
sha256sum "$X" "$P" "$ARTIFACT" "$PROMPT" "$RUNNER" "$SCRIPT" "$OUT/case.json" \
    > "$OUT/inputs.sha256"
inputs_ready=1
clear_specialize_environment
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_STREAM_MAX_ROWS=2048
export MESH_SPECIALIZE_KV_DTYPE="$identity_kv" MESH_SPECIALIZE_DECODE_GRAPH="$identity_graph" MESH_SPECIALIZE_VERIFY_GRAPH="$identity_graph"
export MESH_SPECIALIZE_CANONICAL_TARGET="$canonical" MESH_SPECIALIZE_BOUNDARY_VERIFY_DIAGNOSTIC=on
export MESH_SPECIALIZE_GDN_CANONICAL_INPUT="$gdn_canonical_input"
export MESH_SPECIALIZE_GDN_CANONICAL_OUTPUT="$gdn_canonical_output"
export MESH_SPECIALIZE_GDN_LAYER0_MLP="$gdn_layer0_mlp"
export MESH_SPECIALIZE_GDN_VERIFY_MLP="$gdn_verify_mlp"
export MESH_SPECIALIZE_VERIFY_SHARED_SWIGLU="$shared_swiglu"
export MESH_SPECIALIZE_GDN_VERIFY_ATTENTION="$gdn_verify_attention"
export TMPDIR="$OUT/tmp" CUDA_CACHE_PATH="$OUT/cuda" XDG_CACHE_HOME="$OUT/cache"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export NODE_COMPILE_CACHE="$OUT/cache/node" BUN_RUNTIME_TRANSPILER_CACHE_PATH="$OUT/cache/bun"
mkdir "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
env | LC_ALL=C sort | grep -E '^(MESH_SPECIALIZE_|CUDA_VISIBLE_DEVICES=|TMPDIR=|TMP=|TEMP=|CUDA_CACHE_PATH=|XDG_CACHE_HOME=|NODE_COMPILE_CACHE=|BUN_RUNTIME_TRANSPILER_CACHE_PATH=)' \
    > "$OUT/environment.txt"

observed=1
snapshot_environment before > "$OUT/snapshot-before.log" 2>&1
# Use the reviewed helper's default bound and admit no candidate injection;
# run_command records the exact native command and log.
unset ROW_TIMEOUT CANDIDATE_ENV
printf 'DEFAULT_IDENTITY_DIAGNOSTIC_START\n'
run_command default-identity "$X" specialize qwen-prefill-boundary-check \
    --artifact "$ARTIFACT" --tokens "@$PROMPT" --ptx "$P" --device 0 \
    --cases "$OUT/case.json" --output "$OUT/native"
printf 'DEFAULT_IDENTITY_DIAGNOSTIC_DONE exit=%s report=%s\n' "$COMMAND_RC" "$OUT/native/case-0000.json"
finish
