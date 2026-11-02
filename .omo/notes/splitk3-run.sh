#!/usr/bin/env bash
# Parent/operator only: the implementation helper must not run this script (GPU0).
# splitk3: 6aec9da837 + splitk3.patch, default bundle RT/helper-splitk3-gates. splitk2 failed its
# first model run (bf16 8192 on: "nonfinite logit at 0") because the arena let a fused K/V
# output alias the live Q quantized input; splitk3 extends those lifetimes (see diag-splitk-pdl.md).
# 0. Repro gate: that exact failing case runs first, once, and the script stops on any failure,
#    printing SPLITK_REPRO_NONFINITE when the report error is a non-finite logit.
# FP8 prefill attention Q|K|V split-K candidate, MESH_SPECIALIZE_FP8_PREFILL_SPLITK=off|on.
# CHANGED arithmetic (fixed-order FP32 final-wave partials): generated IDs are recorded per
# pair but NOT required to match; repeat determinism is checked by the operator.
# 1. Operator check: rows 1/2047/2048/2049, exact + dense operands, vs current Bulk tile and
#    host FP64 at the established tolerance; two candidate launches bitwise equal.
# 2. Seven alternating off/on pairs (AB,BA,...) per KV dtype and prompt length: pg19-8k at
#    8192 tokens and its exact first 2048 raw IDs; 2 output tokens; prefill_seconds.
# 3. NLL gate via RT/inputs/quality-candidate.sh (it takes the GPU lock itself, after ours
#    is released).
set -euo pipefail
OUT=${EVIDENCE_ROOT:?set EVIDENCE_ROOT to a fresh absolute evidence directory}
[[ $OUT == /* ]]
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
BUNDLE=${BUNDLE:-$RT/helper-splitk3-gates}
ARTIFACT=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
mkdir "$OUT"
(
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
    "$RT/inputs/pg19-8k.txt" "$OUT/pg19-2048.txt" "$RT/inputs/quality-candidate.sh" "$0" \
    > "$OUT/inputs.sha256"
nvidia-smi -i 0 > "$OUT/device-before.txt"

# 0. The splitk2 failing case first: BF16 KV, 8192 tokens, split-K on, once.
stem="$OUT/repro-bf16-8192-on"
export MESH_SPECIALIZE_KV_DTYPE=bf16 MESH_SPECIALIZE_FP8_PREFILL_SPLITK=on
env | sort > "$stem.env"
printf 'SPLITK_REPRO_START kv=bf16 length=8192 mode=on\n'
status=0
timeout --kill-after=15s 1800 "$BUNDLE/xtask" specialize qwen-model-bench \
    --artifact "$ARTIFACT" --tokens "@$RT/inputs/pg19-8k.txt" --output-tokens 2 \
    --repetitions 1 --ptx "$BUNDLE/probes.ptx" --device 0 \
    --output "$stem.json" --capacity 40960 > "$stem.log" 2>&1 || status=$?
if jq -e '(.error // "") | test("nonfinite")' "$stem.json" > /dev/null 2>&1; then
    printf 'SPLITK_REPRO_NONFINITE evidence=%s\n' "$stem.json"
    exit 1
fi
if (( status != 0 )); then
    printf 'SPLITK_REPRO_FAIL exit=%s evidence=%s\n' "$status" "$stem.log"
    exit 1
fi
jq -e '.completed == true and (.repetitions[0].generated_token_ids | length) == 2 and
    ([.. | objects | select(has("fp8_prefill_splitk")) | .fp8_prefill_splitk] as $r |
        any($r[]; .enabled == true and .selections >= 64 and
            .last_plan == {"full": 850, "tail": 46, "partials": 170}))' \
    "$stem.json" > "$stem.admission.txt"
printf 'SPLITK_REPRO_PASS\n'
unset MESH_SPECIALIZE_KV_DTYPE MESH_SPECIALIZE_FP8_PREFILL_SPLITK

timeout --kill-after=15s 1800 "$BUNDLE/xtask" specialize fp8-prefill-splitk-check \
    --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/operator.json" \
    > "$OUT/operator.log" 2>&1
jq -e '.all_passed == true and .spill_free == true and (.checks | length) == 8 and
    ([.checks[].rows] | unique) == [1, 2047, 2048, 2049] and
    ([.checks[].operands] | unique) == ["dense", "exact"] and
    all(.checks[]; .all_passed == true and .guards == true and .nonfinite == 0 and
        .tolerance_failures == 0 and .repeat_byte_mismatches == 0 and .oracle_outputs > 0) and
    all(.resources[]; .local_bytes == 0)' "$OUT/operator.json" > "$OUT/operator-admission.txt"
# Existing pair/single tail check must still pass with the generic selector.
timeout --kill-after=15s 1800 "$BUNDLE/xtask" specialize fp8-gemm-tail-check \
    --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/tail-operator.json" \
    > "$OUT/tail-operator.log" 2>&1
jq -e '.all_passed == true' "$OUT/tail-operator.json" > "$OUT/tail-operator-admission.txt"
printf 'SPLITK_OPERATOR_PASS\n'

printf 'pair\tposition\tkv\tinput_tokens\tmode\tprefill_seconds\tdraft_prefill_seconds\tgenerated_ids\n' \
    > "$OUT/samples.tsv"
for kv in bf16 fp8; do
    export MESH_SPECIALIZE_KV_DTYPE=$kv
    for length in 8192 2048; do
        prompt="$RT/inputs/pg19-8k.txt"
        if [[ $length == 2048 ]]; then prompt="$OUT/pg19-2048.txt"; fi
        for pair in {0..6}; do
            modes=(off on)
            if (( pair % 2 )); then modes=(on off); fi
            for position in 0 1; do
                mode=${modes[$position]}
                export MESH_SPECIALIZE_FP8_PREFILL_SPLITK=$mode
                stem="$OUT/$kv-$length-pair$pair-$position-$mode"
                printf 'SPLITK_RUN_START kv=%s length=%s pair=%s mode=%s\n' "$kv" "$length" "$pair" "$mode"
                env | sort > "$stem.env"
                timeout --kill-after=15s 1800 "$BUNDLE/xtask" specialize qwen-model-bench \
                    --artifact "$ARTIFACT" --tokens "@$prompt" --output-tokens 2 \
                    --repetitions 1 --ptx "$BUNDLE/probes.ptx" --device 0 \
                    --output "$stem.json" --capacity 40960 > "$stem.log" 2>&1
                # Selector use: on must report the triple enabled with 64 selections
                # (16 attention layers x 4 chunks at 8192; 16 x 1 at 2048) and the 2048-row plan.
                jq -e --argjson length "$length" --arg mode "$mode" '
                    .completed == true and .configured_capacity == 40960 and
                    (.prompt_token_ids | length) == $length and
                    (.repetitions | length) == 1 and
                    (.repetitions[0].generated_token_ids | length) == 2 and
                    (.repetitions[0].prefill_seconds | type) == "number" and
                    .repetitions[0].prefill_seconds > 0 and
                    (.repetitions[0].draft_prefill_seconds | type) == "number" and
                    ([.. | objects | select(has("fp8_prefill_splitk")) | .fp8_prefill_splitk] as $r |
                        ($r | length) > 0 and
                        all($r[]; .mode == $mode and .enabled == ($mode == "on")) and
                        (if $mode == "on"
                            then any($r[]; .selections >= ($length / 2048 * 16) and
                                .last_plan == {"full": 850, "tail": 46, "partials": 170})
                            else all($r[]; .selections == 0) end))
                ' "$stem.json" > "$stem.admission.txt"
                jq -r --arg pair "$pair" --arg position "$position" --arg kv "$kv" \
                    --arg length "$length" --arg mode "$mode" '
                    .repetitions[0] | [$pair, $position, $kv, $length, $mode, .prefill_seconds,
                        .draft_prefill_seconds, (.generated_token_ids | tojson)] | @tsv
                ' "$stem.json" >> "$OUT/samples.tsv"
            done
            printf 'SPLITK_PAIR_DONE kv=%s length=%s pair=%s\n' "$kv" "$length" "$pair"
        done
    done
done

# Per-cell medians and the paired on-off delta (negative = split-K is faster).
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
printf 'SPLITK_AB_DONE evidence=%s\n' "$OUT"
)

# NLL gate. quality-candidate.sh takes the GPU lock itself; ours is released above.
X="$BUNDLE/xtask" P="$BUNDLE/probes.ptx" OUT="$OUT/quality" \
    ENVSPEC="MESH_SPECIALIZE_FP8_PREFILL_SPLITK=on" KVS="bf16 fp8" WINDOWS="512 4096 8192" \
    bash "$RT/inputs/quality-candidate.sh" > "$OUT/quality.log" 2>&1
grep -E '^QCAND_(ROW|CMP|DONE)' "$OUT/quality.log" > "$OUT/quality-summary.txt" || true
grep -q QCAND_DONE "$OUT/quality.log"
if grep '^QCAND_CMP' "$OUT/quality.log" | grep -qv '"ok":true'; then
    printf 'SPLITK_NLL_FAIL see %s\n' "$OUT/quality-summary.txt"; exit 1
fi
printf 'SPLITK_NLL_PASS evidence=%s\n' "$OUT"
