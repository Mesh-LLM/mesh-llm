#!/usr/bin/env bash
# Parent-only GPU execution. The implementing helper must not run this script.
set -euo pipefail
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w "${GPU_LOCK_WAIT:-0}" 9

RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
BUNDLE=${BUNDLE:-$RT/helper-mtpfc-gates}
OUT=${EVIDENCE_ROOT:?set a fresh absolute evidence directory}
[[ $OUT == /* ]]
mkdir "$OUT"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export PATH="/opt/cuda/bin:/usr/bin:/bin:$PATH" CUDA_VISIBLE_DEVICES=0
export MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_CANONICAL_TARGET=off
export MESH_SPECIALIZE_STREAM_MAX_ROWS=2048 MESH_SPECIALIZE_SPECULATION=mtp4
export MESH_SPECIALIZE_BENCH_TIMING=raw-ids-v2
export MESH_SPECIALIZE_MTP_DRAFT_PREFILL_WIDE_Q8=off
export MESH_SPECIALIZE_MTP_Q8_KV_PREFILL=window
ARTIFACT=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer

timeout --kill-after=30s 1800 "$BUNDLE/xtask" specialize native-mtp-q8-fc-mma-check \
    --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/operator.json" \
    > "$OUT/operator.log" 2>&1
jq -e '.all_passed == true and .candidate == "native_mtp_q8_fc_mma" and
    ([.cases[].tokens] == [2048,1,2047]) and all(.cases[]; .all_passed == true)' \
    "$OUT/operator.json" > "$OUT/operator.admission.txt"

# Exact 2048-ID prefix, without changing the tokenizer/chat template.
python3 - "$RT/inputs/pg19-8k.txt" "$OUT/pg19-2048.txt" <<'PY'
import pathlib
import sys
tokens = pathlib.Path(sys.argv[1]).read_text().strip().split(',')
assert len(tokens) == 8192 and all(t.strip().isdigit() for t in tokens)
with open(sys.argv[2], 'x') as output:
    output.write(','.join(tokens[:2048]) + '\n')
PY
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$RT/inputs/pg19-8k.txt" \
    "$OUT/pg19-2048.txt" "$0" > "$OUT/inputs.sha256"
printf 'pair\tposition\tkv\tinput_tokens\toutputs\tmode\tprefill_seconds\tdraft_prefill_seconds\tcombined_prefill_seconds\tfirst_ids\tacceptance_rate\tms_per_round\n' > "$OUT/samples.tsv"

run_pair() {
    local kv=$1 length=$2 outputs=$3 pair=$4
    local prompt="$RT/inputs/pg19-8k.txt"
    if [[ $length == 2048 ]]; then prompt="$OUT/pg19-2048.txt"; fi
    local modes=(off on)
    if (( pair % 2 )); then modes=(on off); fi
    for position in 0 1; do
        local mode=${modes[$position]}
        export MESH_SPECIALIZE_KV_DTYPE=$kv
        export MESH_SPECIALIZE_MTP_Q8_FC_PREFILL=window
        local selected=Window
        if [[ $mode == on ]]; then
            export MESH_SPECIALIZE_MTP_Q8_FC_PREFILL=mma
            selected=Mma
        fi
        local stem="$OUT/$kv-$length-out$outputs-pair$pair-$position-$mode"
        env | sort > "$stem.env"
        timeout --kill-after=30s 1800 "$BUNDLE/xtask" specialize qwen-model-bench \
            --artifact "$ARTIFACT" --tokens "@$prompt" \
            --output-tokens "$outputs" --repetitions 1 \
            --ptx "$BUNDLE/probes.ptx" --device 0 --output "$stem.json" \
            --capacity 40960 > "$stem.log" 2>&1
        jq -e --argjson length "$length" --argjson outputs "$outputs" \
            --arg selected "$selected" --arg mode "$mode" '
            .completed == true and .configured_capacity == 40960 and
            (.prompt_token_ids | length) == $length and
            (.repetitions | length) == 1 and
            (.repetitions[0].generated_token_ids | length) == $outputs and
            .repetitions[0].prefill_seconds > 0 and
            (.repetitions[0].draft_prefill_seconds | type) == "number" and
            .execution.stream_forward.mtp_q8_prefill_schedule.fc == $selected and
            (if $mode == "on" then
                .execution.stream_forward.mtp_q8_prefill_schedule.mma_fc_enqueues > 0
             else .execution.stream_forward.mtp_q8_prefill_schedule.mma_fc_enqueues == 0 end) and
            .repetitions[0].speculation.rounds > 0 and
            (if $outputs == 256 then
                (.repetitions[0].speculation.acceptance_rate | type) == "number"
             else .repetitions[0].speculation.acceptance_rate == null end)
        ' "$stem.json" > "$stem.admission.txt"
        jq -r --arg pair "$pair" --arg position "$position" --arg kv "$kv" \
            --arg length "$length" --arg outputs "$outputs" --arg mode "$mode" '
            .repetitions[0] | [$pair,$position,$kv,$length,$outputs,$mode,
            .prefill_seconds,.draft_prefill_seconds,
            (.prefill_seconds + .draft_prefill_seconds),
            (.generated_token_ids[0:2] | tojson),.speculation.acceptance_rate,
            (.decode_total_seconds * 1000 / .speculation.rounds)] | @tsv
        ' "$stem.json" >> "$OUT/samples.tsv"
    done
    # Changed draft arithmetic may move acceptance, but target greedy IDs must agree.
    jq -e -s '.[0].prompt_token_ids == .[1].prompt_token_ids and
        .[0].repetitions[0].generated_token_ids == .[1].repetitions[0].generated_token_ids' \
        "$OUT/$kv-$length-out$outputs-pair$pair-0-${modes[0]}.json" \
        "$OUT/$kv-$length-out$outputs-pair$pair-1-${modes[1]}.json" \
        > "$OUT/$kv-$length-out$outputs-pair$pair.identity.txt"
}

for kv in bf16 fp8; do
    for length in 8192 2048; do
        for pair in {0..6}; do run_pair "$kv" "$length" 2 "$pair"; done
    done
    # One 256-output MTP4 pair per dtype, on the measured 8K prompt.
    run_pair "$kv" 8192 256 0
done
printf 'MTPFC_PARENT_BATCH_COMPLETE quality_and_acceptance_review_required=true\n'
