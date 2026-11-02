#!/usr/bin/env bash
# Parent-operated remote collection only. Syntax-tested locally; no GPU run.
# Usage: bash racecheck-current-collect.sh trace|families KV GRAPH NEW_OUT [REVIEWED_FAMILIES]
set -euo pipefail
mode=${1:?trace or families}; kv=${2:?bf16 or fp8}; graph=${3:?off or auto}; dest=${4:?new absolute output}
[[ $mode == trace || $mode == families ]]
[[ $kv == bf16 || $kv == fp8 ]]
[[ $graph == off || $graph == auto ]]
[[ $dest == /* ]]
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
BUNDLE="$RT/attention-bundle-d712954489"
E=${RUNNER_E:?absolute directory containing separately staged reviewed runner/checker overlay}
[[ $E == /* && -d $E && -r $E/run-qualification.sh && -r $E/racecheck-validation/check.py ]]
NSYS=${NSYS:?absolute path to installed nsys executable}
[[ $NSYS == /* && -x $NSYS ]]
# Never mutate the frozen d712 source tree to stage this evidence-only overlay.
source "$E/run-qualification.sh"
declare -F racecheck_coverage >/dev/null
here=$E
ROOT=$RT X="$BUNDLE/xtask" P="$BUNDLE/probes.ptx"
ARTIFACT=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
SANITIZER=/opt/cuda/bin/compute-sanitizer
mkdir "$dest"
OUT=$dest
clear_specialize_environment
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_STREAM_MAX_ROWS=2048
export MESH_SPECIALIZE_KV_DTYPE="$kv" MESH_SPECIALIZE_DECODE_GRAPH="$graph" MESH_SPECIALIZE_VERIFY_GRAPH="$graph"
export TMPDIR="$OUT/tmp" CUDA_CACHE_PATH="$OUT/cuda"
mkdir "$TMPDIR" "$CUDA_CACHE_PATH"
# Empty selectors preserve default attention OFF and permit authentic identical reuse.
unset CANDIDATE_SELECTORS
freeze_candidate_selectors
printf '%s\n' 'Collection prerequisite: parent verifies d712 defaults attention OFF.' > "$OUT/scope.txt"
sha256sum "$X" "$P" "$ARTIFACT" "$ROOT/inputs/wiki-32k.txt" "$E/run-qualification.sh" \
    "$E/racecheck-validation/check.py" "$0" > "$OUT/inputs.sha256"
"$NSYS" --version > "$OUT/nsys-version.txt"
"$SANITIZER" --version > "$OUT/sanitizer-version.txt"
/opt/cuda/bin/ptxas --version > "$OUT/ptxas-version.txt"
/opt/cuda/bin/nvdisasm --version > "$OUT/nvdisasm-version.txt"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w "${GPU_LOCK_WAIT:-0}" 9
collection_finish() {
    local rc=$? postcheck=0
    trap - EXIT
    if [[ ${COLLECTION_OBSERVED:-0} == 1 ]]; then
        snapshot_environment after || postcheck=1
        cmp -s "$OUT/services-before.txt" "$OUT/services-after.txt" || postcheck=1
        cmp -s "$OUT/containers-before.txt" "$OUT/containers-after.txt" || postcheck=1
        if [[ $postcheck != 0 ]]; then
            printf 'collection service/container postcheck failed\n' >&2
            rc=2
        fi
    fi
    exit "$rc"
}
trap collection_finish EXIT
COLLECTION_OBSERVED=1
snapshot_environment before
nvidia-smi -i 0 -q -x > "$OUT/gpu.xml"
if [[ $mode == trace ]]; then
    cases="$OUT/cases.json"
    jq -n --arg kv "$kv" --arg graph "$graph" '[{prompt_tokens:2049,chunk_rows:2048,
        capacity:40960,output_tokens:16,path:"fresh",depth:4,graph:$graph,kv:$kv,
        stop_tokens:[],failure:"none"}]' > "$cases"
    run_command trace "$NSYS" profile --trace=cuda --cuda-graph-trace=node --sample=none \
        --cpuctxsw=none --force-overwrite=false --export=sqlite --output "$OUT/trace" \
        env MESH_SPECIALIZE_CANONICAL_TARGET=off "$X" specialize qwen-prefill-boundary-check \
        --artifact "$ARTIFACT" --tokens "@$ROOT/inputs/wiki-32k.txt" --ptx "$P" --device 0 \
        --cases "$cases" --output "$OUT/trace-native"
    [[ $COMMAND_RC == 0 ]]
    jq -e '.all_passed == true and .cases == 1' "$OUT/trace-native/summary.json" >/dev/null
    case_passed "$OUT/trace-native/case-0000.json" boundary "$cases"
    run_command globaldump env MESH_SPECIALIZE_CANONICAL_TARGET=off "$SANITIZER" --tool memcheck \
        --error-exitcode 3 --dump-kernel-launches --print-limit 0 --show-backtrace no \
        --log-file "$OUT/global.dump" "$X" specialize qwen-prefill-boundary-check \
        --artifact "$ARTIFACT" --tokens "@$ROOT/inputs/wiki-32k.txt" --ptx "$P" --device 0 \
        --cases "$cases" --output "$OUT/global-native"
    dump_rc=$COMMAND_RC
    printf '%s\n' "$dump_rc" > "$OUT/globaldump.exit"
    sanitizer_passed memcheck "$OUT/global.dump"
    if [[ $dump_rc == 0 ]] && case_passed "$OUT/global-native/case-0000.json" boundary "$cases"; then
        printf 'exact boundary receipt; instrumentation inventory only\n' > "$OUT/globaldump.scope.txt"
    elif [[ $dump_rc == 0 || $dump_rc == 1 ]] &&
        memcheck_only_identity_drift "$OUT/global-native/case-0000.json"; then
        printf 'memcheck-only identity drift; instrumentation inventory only; not numerical or replay acceptance\n' \
            > "$OUT/globaldump.scope.txt"
    else
        printf 'global dump lacks exact receipt or established memcheck-only identity drift\n' >&2
        exit 1
    fi
    run_command assemble /opt/cuda/bin/ptxas --gpu-name sm_120a --verbose "$P" --output-file "$OUT/probes.cubin"
    [[ $COMMAND_RC == 0 ]]
    run_command sass /opt/cuda/bin/nvdisasm "$OUT/probes.cubin"
    [[ $COMMAND_RC == 0 ]]
else
    RACECHECK_FAMILIES=${5:?absolute reviewed fresh-dump-derived family list}
    [[ $RACECHECK_FAMILIES == /* && -s $RACECHECK_FAMILIES ]]
    cp "$RACECHECK_FAMILIES" "$OUT/reviewed-families.txt"
    RACECHECK_FAMILIES="$OUT/reviewed-families.txt"
    # Expected missing-proof admission failure after authentic precollection.
    unset RACECHECK_REUSE_BF16_AUTO RACECHECK_REUSE_BF16_OFF RACECHECK_REUSE_FP8_AUTO RACECHECK_REUSE_FP8_OFF
    unset RACECHECK_CONFIG_BF16_AUTO RACECHECK_CONFIG_BF16_OFF RACECHECK_CONFIG_FP8_AUTO RACECHECK_CONFIG_FP8_OFF
    : > "$OUT/rows.jsonl"
    stack_racecheck_union "$kv" "$graph"
    jq -e 'all(.passed == false)' "$OUT/rows.jsonl" >/dev/null
    printf 'PRECOLLECTION_ONLY admission failed as expected; review every family process before reuse.\n'
fi
