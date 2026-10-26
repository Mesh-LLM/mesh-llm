#!/usr/bin/env bash
# Invoke with bash on Carrack. Prepared only; never resumes an existing OUT.
set -euo pipefail
umask 077
ROOT=$(cd "${1:?usage: bash run-next-carrack-batch.sh ROOT}" && pwd)
[[ $ROOT == /home/ndizazzo/dev/mesh/worktrees/parity4-20261025 ]]
OUT=${EVIDENCE_ROOT:?set a new absolute EVIDENCE_ROOT}
[[ $OUT == /* ]]
WAIT=${GPU_LOCK_WAIT:-0}
LIMIT=${ROW_TIMEOUT:-7200}
[[ $WAIT =~ ^[0-9]+$ && $LIMIT =~ ^[1-9][0-9]*$ ]]
for cmd in jq python3 sha256sum flock timeout docker systemctl nvidia-smi df find sort xargs date; do
    command -v "$cmd" >/dev/null
done
X="$ROOT/shared-swiglu-model-bundle/xtask"
P="$ROOT/shared-swiglu-model-bundle/probes.ptx"
ARTIFACT=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
PROMPT="$ROOT/inputs/wiki-32k.txt"
SANITIZER=/opt/cuda/bin/compute-sanitizer
X_SHA=9af76b8c549a5aa8ec300fceaee45d052722718c18e797755c82d0bc9f15dbd7
P_SHA=ae29ce507e1bd93a8af0f0680482a3928b5147c0a5f160e07f621ca9a277811d
for file in "$X" "$P" "$ARTIFACT" "$PROMPT"; do [[ -f $file && -r $file ]]; done
[[ -x $X && -x $SANITIZER ]]
mkdir "$OUT"
: > "$OUT/rows.jsonl"

snapshot_environment() {
    local suffix=$1 unit state load rc failed=0
    docker inspect --format '{{.State.Running}}' comfyui-mcp \
        > "$OUT/comfy-$suffix.txt" 2> "$OUT/comfy-$suffix.stderr" || failed=1
    : > "$OUT/services-$suffix.txt"
    for unit in ninfer-qwen38.service battlecity-comfy.service; do
        rc=0
        state=$(systemctl --user is-active "$unit" 2>> "$OUT/services-$suffix.stderr") || rc=$?
        load=$(systemctl --user show "$unit" -p LoadState --value \
            2>> "$OUT/services-$suffix.stderr") || { failed=1; load=unknown; }
        printf '%s state=%s load=%s exit=%s\n' "$unit" "$state" "$load" "$rc" \
            >> "$OUT/services-$suffix.txt"
        if [[ $rc == 4 ]]; then
            [[ $load == not-found ]] || failed=1
        elif [[ $rc != 0 && $rc != 3 ]]; then
            failed=1
        fi
    done
    return "$failed"
}

inventory() {
    local op kv graph path n depth tool window arm
    for op in prefill-small-kernels-check kv-fp8-prompt-mma-v3-check \
        attn-prep-fused-check fp8-gemm-tail-check gdn-prefill-fused-check \
        nvfp4-verify-down-v2-check gdn-verify-v2-check mtp-draft-fp8-kv-check \
        prefill-residual-norm-check kv-fp8-verify-v2-check kv-fp8-grouped-check \
        kv-fp8-prompt-mma-check kv-fp8-verify-mma-check verify-down-add-check \
        verify-fp8-swiglu-check fp8-verify-path-check canonical-fp8-rows-check \
        canonical-fp8-add-rows-check canonical-nvfp4-rows-check canonical-gdn-conv-check \
        canonical-fp8-attention-check canonical-bf16-attention-check; do
        printf 'operator/%s\n' "$op"
        for tool in memcheck synccheck racecheck; do printf 'sanitizer/%s/%s\n' "$tool" "$op"; done
    done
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

finish() {
    local rc=$?
    trap - EXIT
    set +e
    if [[ ${OBSERVED:-0} == 1 ]]; then
        snapshot_environment after || rc=2
        cmp -s "$OUT/comfy-before.txt" "$OUT/comfy-after.txt" || rc=2
        cmp -s "$OUT/services-before.txt" "$OUT/services-after.txt" || rc=2
    fi
    jq -n --argjson rc "$rc" --rawfile required "$OUT/selected-rows.txt" \
        --rawfile inventory "$OUT/required-rows.txt" \
        --slurpfile rows "$OUT/rows.jsonl" '
        ($required|split("\n")|map(select(length>0))) as $ids |
        [$ids[] as $id | [$rows[]|select(.id==$id)] as $found |
            if ($found|length)==1 then $found[0]
            else {id:$id,passed:false,exit_code:null,reason:"unrun"} end] as $actual |
        {scope:"combined canonical + shared-down + shared-SwiGLU affected-stack racecheck",
         required_ids:$ids,rows:$actual,runner_exit_code:$rc,
         complete:($rc==0 and ($rows|length)==4 and ($actual|all(.passed==true))),
         all_passed:($rc==0 and ($rows|length)==4 and ($actual|all(.passed==true))),
         unrun_ids:[$actual[]|select(.reason=="unrun")|.id],
         full_qualification_complete:false,full_inventory_rows:406,
         full_required_ids:($inventory|split("\n")|map(select(length>0))),
         outside_batch_ids:($inventory|split("\n")|map(select(length>0)) - $ids),
         claim:"four bounded affected-stack racecheck partitions only; no quality or performance claim"}' \
        > "$OUT/summary.json"
    local summary_rc=$?
    (( summary_rc == 0 )) || rc=2
    # No output changes after this manifest. Failed and partial runs are retained too.
    (
        cd "$OUT" || exit 2
        mapfile -d '' -t evidence_files < <(find . -type f ! -name SHA256SUMS -print0 | LC_ALL=C sort -z)
        sha256sum "${evidence_files[@]}" > SHA256SUMS
    ) || rc=2
    printf 'CARRACK_RACECHECK exit=%s evidence=%s\n' "$rc" "$OUT"
    exit "$rc"
}
for kv in bf16 fp8; do
    for graph in off auto; do printf 'stack-sanitizer/%s/%s/racecheck\n' "$kv" "$graph"; done
done > "$OUT/selected-rows.txt"
trap finish EXIT
inventory > "$OUT/required-rows.txt"
jq -en --rawfile inventory "$OUT/required-rows.txt" '
    ($inventory|split("\n")|map(select(length>0))) as $ids |
    ($ids|length)==406 and ($ids|unique|length)==406' > "$OUT/inventory-gate.log"
cp -- "$0" "$OUT/runner.sh"
printf '%s  %s\n' "$X_SHA" "$X" "$P_SHA" "$P" > "$OUT/bundle-pins.sha256"
sha256sum -c "$OUT/bundle-pins.sha256" > "$OUT/bundle-pins-check.log" 2>&1
sha256sum "$X" "$P" "$ARTIFACT" "$PROMPT" "$SANITIZER" "$0" > "$OUT/inputs.sha256"
# Validate real comma-delimited IDs; retain precisely the consumed prefix.
python3 - "$PROMPT" "$OUT/prompt-2049.json" <<'PY'
import json
import pathlib
import sys
parts = pathlib.Path(sys.argv[1]).read_text().strip().split(',')
assert len(parts) >= 2049 and all(p.strip().isdigit() for p in parts)
tokens = [int(p) for p in parts]
assert all(0 <= t <= 4294967295 for t in tokens)
with open(sys.argv[2], 'x') as f:
    json.dump(tokens[:2049], f)
PY
# Open the existing lock inode without replacing/truncating it; acquire only once.
[[ -f /tmp/mesh-specialize-gpu0.lock ]]
exec 9<>/tmp/mesh-specialize-gpu0.lock
flock -w "$WAIT" 9
OBSERVED=1
snapshot_environment before
[[ $(<"$OUT/comfy-before.txt") == false ]]
sha256sum -c "$OUT/inputs.sha256" > "$OUT/input-recheck.log" 2>&1
nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits > "$OUT/gpu-free-before.txt"
free=$(<"$OUT/gpu-free-before.txt")
[[ $free =~ ^[[:space:]]*[0-9]+[[:space:]]*$ && $free -ge 30000 ]]
available=$(df -B1 --output=avail "$OUT" | tr -cd '0-9\n' | tr -d '\n')
# Retain the established full-matrix reserve: no measured upper byte bound for
# this bundle's four-case sidecars exists, so do not invent a smaller guarantee.
(( available >= 250000000000 ))
date -u +%FT%TZ > "$OUT/start-utc.txt"
uname -a > "$OUT/runtime.txt"
nvidia-smi >> "$OUT/runtime.txt"
"$SANITIZER" --version > "$OUT/sanitizer-version.txt" 2>&1
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_STREAM_MAX_ROWS=2048
export MESH_SPECIALIZE_CANONICAL_TARGET=on
export MESH_SPECIALIZE_CANONICAL_SHARED_DOWN=on MESH_SPECIALIZE_CANONICAL_SHARED_SWIGLU=on

case_passed() {
    jq -e --slurpfile expected "$2" --slurpfile tokens "$OUT/prompt-2049.json" '
        def blob: type=="object" and (.bytes|type)=="number" and .bytes>0 and
            (.sha256|type)=="string" and (.sha256|test("^[0-9a-f]{64}$"));
        def state: type=="object" and .capacity==40960 and .poisoned==false and
            (.past|type)=="number" and (.regions|type)=="array" and (.regions|length)>0 and
            all(.regions[]; (.data|blob) and .range.bytes==.data.bytes);
        def state_digest: {capacity,past,poisoned,
            regions:[.regions[]|{range,data:(.data|{bytes,sha256})}]};
        def snapshot: {first,index,phase,rows,hidden:(.hidden|{bytes,sha256}),
            target:(.target|state_digest),
            draft:(if .draft==null then null else (.draft|state_digest) end)};
        . as $receipt |
        .schema=="prefill-boundary-v2" and .all_passed==true and
        (.request|del(.tokens))==($expected[0][0]|del(.prompt_tokens)) and
        .request.tokens==$tokens[0] and (.request.tokens|length)==2049 and
        all(.run,.skip; (.boundaries|type)=="array" and (.boundaries|length)>0 and
            all(.boundaries[]; (.hidden|blob) and (.target|state) and
                (if .draft==null then true else (.draft|state) end))) and
        ([.run.boundaries[]|snapshot])==([.skip.boundaries[]|snapshot]) and
        all(.run.continuation,.skip.continuation;
            .ordinary_ids==.speculative_ids and (.ordinary_ids|length)==16 and
            .stopped==false and .discarded_after_stop==0 and
            (.target|state) and (.draft|state)) and
        (.run.continuation.target|state_digest)==(.skip.continuation.target|state_digest) and
        (.run.continuation.draft|state_digest)==(.skip.continuation.draft|state_digest) and
        .execution.canonical_target.enabled==true and
        (.execution.canonical_target.projection_mlp_conv_enqueues|type)=="number" and
        .execution.canonical_target.projection_mlp_conv_enqueues>0 and
        (.execution.canonical_target.shared_down_enqueues|type)=="number" and
        .execution.canonical_target.shared_down_enqueues>0 and
        (.execution.canonical_target.shared_swiglu_enqueues|type)=="number" and
        .execution.canonical_target.shared_swiglu_enqueues>0' "$1"
}

sanitizer_passed() {
    # Same required completed racecheck summary as run-qualification.sh, plus
    # reject contradictory nonzero summaries even when a clean line also exists.
    if grep -Eq '(ERROR SUMMARY:[[:space:]]*[1-9][0-9,]* errors|RACECHECK SUMMARY:[[:space:]]*[1-9][0-9,]* hazards|[1-9][0-9,]* errors,|[1-9][0-9,]* warnings\))' "$1"; then
        return 1
    fi
    grep -Eq 'RACECHECK SUMMARY: 0 hazards displayed \(0 errors, 0 warnings\)' "$1"
}

for kv in bf16 fp8; do
    for graph in off auto; do
        id="stack-sanitizer/$kv/$graph/racecheck"
        dir="$OUT/$kv-$graph"
        mkdir "$dir"
        export MESH_SPECIALIZE_KV_DTYPE="$kv"
        export MESH_SPECIALIZE_DECODE_GRAPH="$graph" MESH_SPECIALIZE_VERIFY_GRAPH="$graph"
        export TMPDIR="$dir/tmp" TMP="$dir/tmp" TEMP="$dir/tmp"
        export CUDA_CACHE_PATH="$dir/tmp/cuda" XDG_CACHE_HOME="$dir/tmp/cache"
        mkdir -p "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
        env | LC_ALL=C sort | grep -E '^(MESH_SPECIALIZE_|CUDA_|TMPDIR=|TMP=|TEMP=|XDG_CACHE_HOME=|PATH=|LD_LIBRARY_PATH=)' > "$dir/environment.txt"
        jq -n --arg kv "$kv" --arg graph "$graph" '[{prompt_tokens:2049,chunk_rows:2048,
            capacity:40960,output_tokens:16,path:"fresh",depth:4,graph:$graph,kv:$kv,
            stop_tokens:[],failure:"none"}]' > "$dir/cases.json"
        sha256sum -c "$OUT/inputs.sha256" > "$dir/input-recheck.log" 2>&1
        args=(timeout --kill-after=15s "$LIMIT" "$SANITIZER" --tool racecheck --error-exitcode 3
            "$X" specialize qwen-prefill-boundary-check --artifact "$ARTIFACT"
            --tokens "@$PROMPT" --ptx "$P" --device 0 --cases "$dir/cases.json" --output "$dir/native")
        printf '%q ' "${args[@]}" > "$dir/command.sh"
        printf '\n' >> "$dir/command.sh"
        date -u +%FT%TZ > "$dir/start-utc.txt"
        printf 'CARRACK_RACECHECK_START id=%s\n' "$id"
        rc=0
        "${args[@]}" > "$dir/racecheck.log" 2>&1 || rc=$?
        date -u +%FT%TZ > "$dir/end-utc.txt"
        passed=false
        if [[ $rc == 0 ]] &&
            jq -e '.all_passed==true and .cases==1' "$dir/native/summary.json" > "$dir/summary-gate.log" 2>&1 &&
            case_passed "$dir/native/case-0000.json" "$dir/cases.json" > "$dir/all_run_skip-gate.log" 2>&1 &&
            sanitizer_passed "$dir/racecheck.log"; then passed=true; fi
        digest=""
        if [[ -f $dir/native/case-0000.json ]]; then
            digest=$(sha256sum "$dir/native/case-0000.json"); digest=${digest%% *}
        fi
        jq -nc --arg id "$id" --argjson rc "$rc" --argjson passed "$passed" \
            --arg report "$dir/native/case-0000.json" --arg digest "$digest" \
            '{id:$id,exit_code:$rc,passed:$passed,report:$report,report_sha256:$digest,
              all_run_skip:$passed}' >> "$OUT/rows.jsonl"
        [[ $passed == true ]] || exit 1
        printf 'CARRACK_RACECHECK_PASS id=%s\n' "$id"
    done
done
date -u +%FT%TZ > "$OUT/end-utc.txt"
