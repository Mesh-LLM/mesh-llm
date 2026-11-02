#!/usr/bin/env bash
# Parent/operator only: the implementation helper must not run this script (GPU0).
# Producer-warp FP8 128x256 mainloop, MESH_SPECIALIZE_FP8_PREFILL_MAINLOOP=off|on (default off).
# EXACT arithmetic (same fragments, same per-accumulator K32 order, same FP32 partials, scale
# order and BF16 rounding): generated IDs are REQUIRED to match in every off/on pair.
# 1. Operator check: rows 1/2047/2048/2049, qkv+z pair and qkv single, split plan and unsplit
#    grid; bitwise vs the current entries and host FP64 at the established tail tolerance.
#    Plus the existing fp8-gemm-tail-check (helpers were only made visible to the new entry).
# 2. Seven alternating off/on pairs (AB,BA,...) per KV dtype and prompt length: pg19-8k at
#    8192 tokens and its exact first 2048 raw IDs; 2 output tokens; prefill_seconds.
# No NLL gate: the class is EXACT and identity is required instead.
set -euo pipefail
OUT=${EVIDENCE_ROOT:?set EVIDENCE_ROOT to a fresh absolute evidence directory}
[[ $OUT == /* ]]
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
BUNDLE=${BUNDLE:-$RT/helper-fp8ml-gates}
ARTIFACT=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
mkdir "$OUT"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock 9
export TMPDIR="$OUT/tmp" CUDA_CACHE_PATH="$OUT/cuda-cache" XDG_CACHE_HOME="$OUT/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export PATH="/opt/cuda/bin:/usr/bin:/bin:$PATH" CUDA_VISIBLE_DEVICES=0
export MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_CANONICAL_TARGET=off
export MESH_SPECIALIZE_STREAM_MAX_ROWS=2048 MESH_SPECIALIZE_SPECULATION=mtp4
export MESH_SPECIALIZE_BENCH_TIMING=raw-ids-v2
(cd "$BUNDLE" && sha256sum -c SHA256SUMS) > "$OUT/bundle-verify.txt"

python3 - "$RT/inputs/pg19-8k.txt" "$OUT/pg19-2048.txt" <<'PY'
import pathlib
import sys
tokens = pathlib.Path(sys.argv[1]).read_text().strip().split(',')
assert len(tokens) == 8192, len(tokens)
assert all(t.strip().isdigit() for t in tokens)
with open(sys.argv[2], 'x') as output:
    output.write(','.join(tokens[:2048]) + '\n')
PY
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$BUNDLE/SOURCE_REVISION" \
    "$RT/inputs/pg19-8k.txt" "$OUT/pg19-2048.txt" "$0" > "$OUT/inputs.sha256"
nvidia-smi -i 0 > "$OUT/device-before.txt"

timeout --kill-after=15s 1800 "$BUNDLE/xtask" specialize fp8-prefill-mainloop-check \
    --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/operator.json" \
    > "$OUT/operator.log" 2>&1
jq -e '.all_passed == true and .arithmetic_class == "EXACT" and .spill_free == true and
    .register_bound == true and (.cases | length) == 16 and
    ([.cases[].rows] | unique) == [1, 2047, 2048, 2049] and
    all(.cases[]; .all_passed == true and .guards == true and .finite == true and
        .bit_mismatch_count == 0 and .fp64_tolerance_failures == 0) and
    any(.cases[]; .split and .production_admitted) and
    any(.cases[]; .split and .forced_split) and
    any(.cases[]; (.split | not) and .plan.tail == 0)' "$OUT/operator.json" \
    > "$OUT/operator-admission.txt"
timeout --kill-after=15s 1800 "$BUNDLE/xtask" specialize fp8-gemm-tail-check \
    --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/tail-operator.json" \
    > "$OUT/tail-operator.log" 2>&1
jq -e '.all_passed == true' "$OUT/tail-operator.json" > "$OUT/tail-operator-admission.txt"
printf 'FP8ML_OPERATOR_PASS\n'

printf 'pair\tposition\tkv\tinput_tokens\tmode\tprefill_seconds\tdraft_prefill_seconds\tgenerated_ids\n' \
    > "$OUT/samples.tsv"
for kv in bf16 fp8; do
    export MESH_SPECIALIZE_KV_DTYPE=$kv
    # HEAD 2094d80696 regression: VERIFY_ATTENTION_MMA (default on) rejects FP8 KV at startup.
    # Both arms of every FP8 pair get the same override; BF16 arms keep the default.
    if [[ $kv == fp8 ]]; then
        export MESH_SPECIALIZE_VERIFY_ATTENTION_MMA=off
    else
        unset MESH_SPECIALIZE_VERIFY_ATTENTION_MMA
    fi
    for length in 8192 2048; do
        prompt="$RT/inputs/pg19-8k.txt"
        if [[ $length == 2048 ]]; then prompt="$OUT/pg19-2048.txt"; fi
        for pair in {0..6}; do
            modes=(off on)
            if (( pair % 2 )); then modes=(on off); fi
            for position in 0 1; do
                mode=${modes[$position]}
                export MESH_SPECIALIZE_FP8_PREFILL_MAINLOOP=$mode
                stem="$OUT/$kv-$length-pair$pair-$position-$mode"
                printf 'FP8ML_RUN_START kv=%s length=%s pair=%s mode=%s\n' "$kv" "$length" "$pair" "$mode"
                env | sort > "$stem.env"
                timeout --kill-after=15s 1800 "$BUNDLE/xtask" specialize qwen-model-bench \
                    --artifact "$ARTIFACT" --tokens "@$prompt" --output-tokens 2 \
                    --repetitions 1 --ptx "$BUNDLE/probes.ptx" --device 0 \
                    --output "$stem.json" --capacity 40960 > "$stem.log" 2>&1
                # Selector use: on must route every 128x256 launch through the producer entry:
                # at least 48 split GDN qkv+z launches per 2048-row chunk plus unsplit grids.
                jq -e --argjson length "$length" --arg mode "$mode" '
                    .completed == true and .configured_capacity == 40960 and
                    (.prompt_token_ids | length) == $length and
                    (.repetitions | length) == 1 and
                    (.repetitions[0].generated_token_ids | length) == 2 and
                    (.repetitions[0].prefill_seconds | type) == "number" and
                    .repetitions[0].prefill_seconds > 0 and
                    (.repetitions[0].draft_prefill_seconds | type) == "number" and
                    ([.. | objects | select(has("fp8_prefill_mainloop")) | .fp8_prefill_mainloop
                        | select(. != null)] as $r |
                        ($r | length) > 0 and all($r[]; .mode == $mode and .arithmetic_class == "EXACT") and
                        (if $mode == "on"
                            then any($r[]; .threads == 288 and .resources[1] == 0 and
                                .split_launches >= ($length / 2048 * 48) and .unsplit_launches > 0)
                            else all($r[]; .split_launches == 0 and .unsplit_launches == 0) end))
                ' "$stem.json" > "$stem.admission.txt"
                jq -r --arg pair "$pair" --arg position "$position" --arg kv "$kv" \
                    --arg length "$length" --arg mode "$mode" '
                    .repetitions[0] | [$pair, $position, $kv, $length, $mode, .prefill_seconds,
                        .draft_prefill_seconds, (.generated_token_ids | tojson)] | @tsv
                ' "$stem.json" >> "$OUT/samples.tsv"
            done
            # EXACT: identical prompt and generated IDs in both arms of every pair.
            jq -e -s '.[0].prompt_token_ids == .[1].prompt_token_ids and
                .[0].repetitions[0].generated_token_ids == .[1].repetitions[0].generated_token_ids' \
                "$OUT/$kv-$length-pair$pair-0-${modes[0]}.json" \
                "$OUT/$kv-$length-pair$pair-1-${modes[1]}.json" \
                > "$OUT/$kv-$length-pair$pair.identity.txt"
            printf 'FP8ML_PAIR_DONE kv=%s length=%s pair=%s\n' "$kv" "$length" "$pair"
        done
    done
done

# Per-cell medians and the paired on-off delta (negative = producer mainloop is faster).
python3 - "$OUT/samples.tsv" > "$OUT/summary.tsv" <<'PY'
import csv
import statistics
import sys
rows = list(csv.DictReader(open(sys.argv[1]), delimiter='\t'))
print('kv\tinput_tokens\toff_median_s\ton_median_s\tpaired_delta_median_s\tpaired_delta_pct\t'
      'pairs_on_faster\tids_identical_pairs')
for kv in ('bf16', 'fp8'):
    for length in ('8192', '2048'):
        cell = [r for r in rows if r['kv'] == kv and r['input_tokens'] == length]
        pairs = {}
        for r in cell:
            pairs.setdefault(r['pair'], {})[r['mode']] = r
        off = [float(p['off']['prefill_seconds']) for p in pairs.values()]
        on = [float(p['on']['prefill_seconds']) for p in pairs.values()]
        delta = [b - a for a, b in zip(off, on)]
        same = sum(p['off']['generated_ids'] == p['on']['generated_ids'] for p in pairs.values())
        m = statistics.median(off)
        print(f"{kv}\t{length}\t{m:.6f}\t{statistics.median(on):.6f}\t"
              f"{statistics.median(delta):.6f}\t{100 * statistics.median(delta) / m:.3f}\t"
              f"{sum(d < 0 for d in delta)}/{len(delta)}\t{same}/{len(pairs)}")
PY
nvidia-smi -i 0 > "$OUT/device-after.txt"
printf 'FP8ML_AB_DONE evidence=%s\n' "$OUT"
