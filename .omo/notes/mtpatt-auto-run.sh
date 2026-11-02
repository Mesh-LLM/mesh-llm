#!/usr/bin/env bash
# Parent-only GPU qualification of MESH_SPECIALIZE_MTP_ATTENTION unset = auto. Helpers must not
# execute this script. Bundle: RT/helper-mtpatt-auto-gates = a8f0018ee2 + mtpatt-auto.patch.
# Run on Carrack as a memory-capped systemd user unit (an unlimited racecheck was OOM-killed at 48G):
#
#   systemd-run --user --unit=parity-mtpatt-auto --working-directory=$RT -p MemoryMax=48G \
#     -p MemorySwapMax=8G /usr/bin/bash -c "EVIDENCE_ROOT=/data/parity4-evidence-20261025/mtpatt-auto-20261031 \
#       bash inputs/mtpatt-auto-run.sh > tmp/mtpatt-auto.out 2>&1"
#
# Order: (a) sanitizers on the BF16 MTP4 2049-token boundary case, selector unset (auto), graphs
# auto and off: memcheck, synccheck unfiltered; racecheck filtered to kns=mtp_ and
# kns=attention_split_fine_bf16_mma with --launch-count 200. Any failure stops before (b).
# (b) FP8 KV regression: MTP4 pg19-8k 256 outputs, draft FP8 KV at its default, selector unset vs
# off: both must start and complete with identical IDs, and auto must apply the candidate 0 times.
# (c) BF16 confirmation: unset vs off (plus explicit on): unset must report selected=auto with
# applied>0 and IDs equal to explicit on; off applies 0. Unset-vs-off identity is recorded only.
set -uo pipefail
OUT=${EVIDENCE_ROOT:?EVIDENCE_ROOT required (new absolute directory)}
[[ $OUT == /* ]] || { echo "EVIDENCE_ROOT must be absolute" >&2; exit 2; }
cg=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)
mem_max=$(cat "$cg/memory.max" 2>/dev/null || echo max)
[[ $mem_max != max ]] || { echo "refusing to run without a cgroup MemoryMax (see header)" >&2; exit 2; }
exec 9>/tmp/mesh-specialize-gpu0.lock
flock 9 # blocking: wait for any queued GPU work, never skip
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
BUNDLE=${RUNTIME_BUNDLE:-$RT/helper-mtpatt-auto-gates}
ART=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
TOKENS=$RT/inputs/pg19-8k.txt
SAN=/usr/local/cuda/bin/compute-sanitizer
mkdir "$OUT" || exit 2
export TMPDIR="$OUT/tmp" CUDA_CACHE_PATH="$OUT/cuda-cache" XDG_CACHE_HOME="$OUT/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
echo "memory.max=$mem_max cgroup=$cg" > "$OUT/memory-limit.txt"
(cd "$BUNDLE" && sha256sum -c SHA256SUMS) > "$OUT/bundle-verify.txt" || { echo "bundle checksum mismatch"; exit 2; }
cp "$BUNDLE/SOURCE_REVISION" "$OUT/"
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$TOKENS" "$RT/inputs/wiki-32k.txt" "$0" > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0
nvidia-smi -i 0 > "$OUT/device-before.txt"

# --- (a) Sanitizers. Case env mirrors mtpops2-run.sh lines 45-70, except MTP_ATTENTION stays
# unset (auto) and MTP_OPS is at its default. The harness rejects a case whose graph differs
# from the process env, so both graph variables follow the case. The boundary report does not
# carry mtp_attention; that auto selects the candidate in this process env (BF16 KV, BF16 V)
# is proven by the (c) bf16-unset report (selected=auto, applied>0) and the host predicate test.
san_failed=0
for graph in auto off; do for tool in memcheck synccheck racecheck; do
    name=san-$graph-$tool
    jq -n --arg graph "$graph" '[{prompt_tokens:2049,chunk_rows:2048,capacity:40960,output_tokens:16,
        path:"fresh",depth:4,graph:$graph,kv:"bf16",stop_tokens:[],failure:"none"}]' > "$OUT/$name-cases.json"
    args=()
    if [[ $tool == racecheck ]]; then
        args=(--kernel-name kns=mtp_ --kernel-name kns=attention_split_fine_bf16_mma --launch-count 200)
    fi
    rc=0
    (for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
    export MESH_SPECIALIZE_DECODE_GRAPH=$graph MESH_SPECIALIZE_VERIFY_GRAPH=$graph
    exec timeout --kill-after=30s 7200 "$SAN" --tool "$tool" "${args[@]}" --error-exitcode 3 \
        "$BUNDLE/xtask" specialize qwen-prefill-boundary-check --artifact "$ART" \
        --tokens "@$RT/inputs/wiki-32k.txt" --ptx "$BUNDLE/probes.ptx" --device 0 \
        --cases "$OUT/$name-cases.json" --output "$OUT/$name" > "$OUT/$name.log" 2>&1) || rc=$?
    errs=$(grep -oE "ERROR SUMMARY: [0-9]+" "$OUT/$name.log" | tail -1 || true)
    haz=$(grep -oE "RACECHECK SUMMARY: [0-9]+ hazard" "$OUT/$name.log" | tail -1 || true)
    pass=$(jq -r '.passed // .all_passed // "?"' "$OUT/$name/case-0000.json" 2>/dev/null || echo "?")
    verdict=PASS
    if (( rc != 0 )) || [[ $pass != true ]]; then verdict=FAIL; fi
    if [[ $tool == racecheck ]]; then
        [[ $haz == "RACECHECK SUMMARY: 0 hazard" ]] || verdict=FAIL
    else
        [[ $errs == "ERROR SUMMARY: 0" ]] || verdict=FAIL
    fi
    [[ $verdict == PASS ]] || san_failed=1
    echo "MTPATTSAN $verdict graph=$graph tool=$tool rc=$rc case_passed=$pass $errs $haz" \
        | tee -a "$OUT/san-summary.txt"
done; done
if (( san_failed )); then echo "MTPATT_AUTO_SAN_FAIL evidence=$OUT"; exit 1; fi
echo "MTPATT_AUTO_SAN_PASS"

# --- (b)/(c) Model runs: MTP4 pg19-8k, 256 outputs, graphs auto, verify MMA at its default.
export MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_SPECULATION=mtp4
export MESH_SPECIALIZE_STREAM_MAX_ROWS=2048 MESH_SPECIALIZE_BENCH_TIMING=raw-ids-v2
export MESH_SPECIALIZE_CANONICAL_TARGET=off MESH_SPECIALIZE_SPECULATION_STOP=none
export MESH_SPECIALIZE_DECODE_GRAPH=auto MESH_SPECIALIZE_VERIFY_GRAPH=auto
run() { # name kv attention(unset|off|on)
    local n=$1 kv=$2 att=$3 rc=0
    local env_args=("MESH_SPECIALIZE_KV_DTYPE=$kv")
    [[ $att == unset ]] || env_args+=("MESH_SPECIALIZE_MTP_ATTENTION=$att")
    printf 'MTPATT_RUN_START %s\n' "$n"
    env -u MESH_SPECIALIZE_MTP_ATTENTION -u MESH_SPECIALIZE_MTP_DRAFT_FP8_KV "${env_args[@]}" \
        timeout --kill-after=15s 1800 "$BUNDLE/xtask" specialize qwen-model-bench \
        --artifact "$ART" --tokens "@$TOKENS" --output-tokens 256 --repetitions 1 \
        --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/$n.json" --capacity 40960 \
        > "$OUT/$n.log" 2>&1 || rc=$?
    jq -c --arg n "$n" --argjson rc "$rc" '.repetitions[0] as $r | $r.speculation as $s |
        {n:$n, rc:$rc, completed, error, mtp_attention:.execution.stream_forward.mtp_attention,
         rounds:$s.rounds, accepted:$s.accepted,
         decode_ms_per_round:(if $s.rounds then $r.decode_total_seconds*1000/$s.rounds else null end),
         draft_ms_per_round:(if $s.rounds then $s.phase_seconds.draft*1000/$s.rounds else null end),
         ids:$r.generated_token_ids}' "$OUT/$n.json" > "$OUT/$n-summary.json" 2>/dev/null \
        || jq -n --arg n "$n" --argjson rc "$rc" '{n:$n, rc:$rc, completed:false, error:"no report"}' \
        > "$OUT/$n-summary.json"
    jq -c 'del(.ids)' "$OUT/$n-summary.json" | tee -a "$OUT/runs.jsonl"
}
ok() { jq -e --arg sel "$2" --argjson applied_pos "$3" '.completed == true and .rc == 0 and
    (.ids|length) == 256 and .rounds > 0 and .mtp_attention.selected == $sel and
    (if $applied_pos then .mtp_attention.applied > 0 else .mtp_attention.applied == 0 end)' \
    "$OUT/$1-summary.json" > /dev/null; }
same_ids() { [[ $(jq -c .ids "$OUT/$1-summary.json") == $(jq -c .ids "$OUT/$2-summary.json") ]]; }
failed=0
check() {
    local verdict=PASS
    "$@" || { verdict=FAIL; failed=1; }
    echo "MTPATT_CHECK $verdict $*" | tee -a "$OUT/checks.txt"
}

# (b) FP8 target KV, draft FP8 KV default (on): unset must not reach the BF16 ensure.
run fp8-unset fp8 unset
run fp8-off fp8 off
check ok fp8-unset auto false
check ok fp8-off off false
check same_ids fp8-unset fp8-off

# (c) BF16 confirmation: unset selects the candidate (identical to explicit on), off does not.
run bf16-unset bf16 unset
run bf16-off bf16 off
run bf16-on bf16 on
check ok bf16-unset auto true
check ok bf16-off off false
check ok bf16-on on true
check same_ids bf16-unset bf16-on
if same_ids bf16-unset bf16-off; then echo "bf16 unset-vs-off ids_equal=true" ; else echo "bf16 unset-vs-off ids_equal=false"; fi \
    | tee -a "$OUT/checks.txt" # CHANGED arithmetic: recorded, not required
nvidia-smi -i 0 > "$OUT/device-after.txt"
if (( failed )); then echo "MTPATT_AUTO_FAIL evidence=$OUT"; exit 1; fi
echo "MTPATT_AUTO_PASS evidence=$OUT"
