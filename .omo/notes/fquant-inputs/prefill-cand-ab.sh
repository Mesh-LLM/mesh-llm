#!/usr/bin/env bash
# Parent/operator only: this CPU-only helper must never execute this script.
set -euo pipefail
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w "${GPU_LOCK_WAIT:-0}" 9

RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
BUNDLE=${BUNDLE:-$RT/head-bundle-a5e57a21db}
OUT=${EVIDENCE_ROOT:?set a fresh absolute evidence directory}
[[ $OUT == /* ]]
mkdir "$OUT"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export PATH="/opt/cuda/bin:/usr/bin:/bin:$PATH" CUDA_VISIBLE_DEVICES=0
export MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_CANONICAL_TARGET=off
export MESH_SPECIALIZE_STREAM_MAX_ROWS=2048 MESH_SPECIALIZE_SPECULATION=mtp4
export MESH_SPECIALIZE_BENCH_TIMING=raw-ids-v2
ARTIFACT=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer

# Use the exact first 2048 raw IDs, not a separately chat-templated prompt.
python3 - "$RT/inputs/pg19-8k.txt" "$OUT/pg19-2048.txt" <<'PY'
import pathlib
import sys
tokens = pathlib.Path(sys.argv[1]).read_text().strip().split(',')
assert len(tokens) == 8192, len(tokens)
assert all(t.strip().isdigit() for t in tokens)
with open(sys.argv[2], 'x') as output:
    output.write(','.join(tokens[:2048]) + '\n')
PY
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$RT/inputs/pg19-8k.txt" \
    "$OUT/pg19-2048.txt" "$0" > "$OUT/inputs.sha256"
printf 'pair\tposition\tkv\tinput_tokens\tmode\tprefill_seconds\tdraft_prefill_seconds\tfirst_generated_ids\n' > "$OUT/samples.tsv"

for kv in bf16 fp8; do
    export MESH_SPECIALIZE_KV_DTYPE=$kv
    for length in 8192 2048; do
        prompt="$RT/inputs/pg19-8k.txt"
        if [[ $length == 2048 ]]; then prompt="$OUT/pg19-2048.txt"; fi
        for pair in {0..6}; do
            # AB, BA, AB, BA, AB, BA, AB; fresh process for every arm.
            modes=(off bulk)
            if (( pair % 2 )); then modes=(bulk off); fi
            for position in 0 1; do
                mode=${modes[$position]}
                export MESH_SPECIALIZE_FP8_SWIGLU_TMA=$mode
                stem="$OUT/$kv-$length-pair$pair-$position-$mode"
                env | sort > "$stem.env"
                "$BUNDLE/xtask" specialize qwen-model-bench \
                    --artifact "$ARTIFACT" --tokens "@$prompt" \
                    --output-tokens 2 --repetitions 1 \
                    --ptx "$BUNDLE/probes.ptx" --device 0 --output "$stem.json" \
                    --capacity 40960 > "$stem.log" 2>&1
                jq -e --argjson length "$length" '
                    .completed == true and .configured_capacity == 40960 and
                    (.prompt_token_ids | length) == $length and
                    (.repetitions | length) == 1 and
                    (.repetitions[0].generated_token_ids | length) == 2 and
                    (.repetitions[0].prefill_seconds | type) == "number" and
                    .repetitions[0].prefill_seconds > 0 and
                    (.repetitions[0].draft_prefill_seconds | type) == "number"
                ' "$stem.json" > "$stem.admission.txt"
                jq -r --arg pair "$pair" --arg position "$position" \
                    --arg kv "$kv" --arg length "$length" --arg mode "$mode" '
                    .repetitions[0] | [$pair, $position, $kv, $length, $mode,
                    .prefill_seconds, .draft_prefill_seconds,
                    (.generated_token_ids[0:2] | tojson)] | @tsv
                ' "$stem.json" >> "$OUT/samples.tsv"
            done
            jq -e -s '.[0].prompt_token_ids == .[1].prompt_token_ids and
                .[0].repetitions[0].generated_token_ids ==
                .[1].repetitions[0].generated_token_ids' \
                "$OUT/$kv-$length-pair$pair-0-${modes[0]}.json" \
                "$OUT/$kv-$length-pair$pair-1-${modes[1]}.json" \
                > "$OUT/$kv-$length-pair$pair.identity.txt"
        done
    done
done
# Target prefill and draft prefill are separate columns; compare their sum too.
# No profiling synchronization, default flips, or changed Q8 selectors.
