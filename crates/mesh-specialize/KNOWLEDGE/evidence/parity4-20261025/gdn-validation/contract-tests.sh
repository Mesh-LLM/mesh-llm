#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
TMP=$(mktemp -d "${TMPDIR:-/tmp}/gdn-contract.XXXXXXXX")
trap 'rm -rf "$TMP"' EXIT
TIMING=$HERE/timing-validate.sh
PRODUCER=$HERE/producer-check.sh
mkdir "$TMP/timing"

expect_pass() {
    local name=$1; shift
    if "$@" > "$TMP/result" 2>&1; then
        printf 'PASS %s\n' "$name"
    else
        printf 'FAIL %s: expected success\n' "$name" >&2
        cat "$TMP/result" >&2
        exit 1
    fi
}
expect_fail() {
    local name=$1; shift
    if "$@" > "$TMP/result" 2>&1; then
        printf 'FAIL %s: expected failure\n' "$name" >&2
        exit 1
    else
        printf 'PASS %s rejected\n' "$name"
    fi
}
for kv in bf16 fp8; do
    for rows in 5 6 7 8 9 10 11; do
        jq -n --argjson rows "$rows" \
            '{repetitions: [range(0;3) | {prefill_seconds: 0.1, input_token_ids: [range(0;$rows)], generated_token_ids: [range(0;32)]}]}' > "$TMP/base"
        for pair in 0 1 2; do
            for arm in control candidate; do
                cp "$TMP/base" "$TMP/timing/$kv-$rows-$pair-$arm.json"
            done
        done
    done
done
# Changed rows are not subject to exact cross-arm output equality.
jq '.repetitions[0].generated_token_ids[0] = 999' "$TMP/timing/bf16-6-0-candidate.json" > "$TMP/edit"
mv "$TMP/edit" "$TMP/timing/bf16-6-0-candidate.json"
expect_pass timing_complete bash "$TIMING" "$TMP/timing"
file=$TMP/timing/bf16-5-0-candidate.json
cp "$file" "$TMP/original"
for spec in \
    'missing_rep|.repetitions |= .[:2]' \
    'extra_rep|.repetitions += [.repetitions[0]]' \
    'zero_timing|.repetitions[0].prefill_seconds = 0' \
    'negative_timing|.repetitions[0].prefill_seconds = -1' \
    'infinite_timing|.repetitions[0].prefill_seconds = 1e999' \
    'missing_timing|del(.repetitions[0].prefill_seconds)' \
    'short_output|.repetitions[0].generated_token_ids |= .[:31]' \
    'invalid_output_id|.repetitions[0].generated_token_ids[0] = null' \
    'missing_input|del(.repetitions[0].input_token_ids)' \
    'short_input|.repetitions[0].input_token_ids |= .[:4]' \
    'input_mismatch|.repetitions[0].input_token_ids[0] = 99' \
    'boundary_mismatch|.repetitions[0].generated_token_ids[0] = 99'; do
    name=${spec%%|*}; filter=${spec#*|}
    jq "$filter" "$TMP/original" > "$file"
    expect_fail "timing_$name" bash "$TIMING" "$TMP/timing"
done
cp "$TMP/original" "$file"
printf '\n{}\n' >> "$file"
expect_fail timing_multiple_documents bash "$TIMING" "$TMP/timing"
cp "$TMP/original" "$file"
mv "$file" "$TMP/removed"
expect_fail timing_missing_file bash "$TIMING" "$TMP/timing"
mv "$TMP/removed" "$file"

jq -n '{repetitions:[{generated_token_ids:[1,2,3,4]},{generated_token_ids:[1,2,3,4]}],execution:{stream_forward:{fp8_prefill_sliced:{selected:{fp8_a16_sliced_t16_w4s1:3}}}}}' > "$TMP/enabled"
jq '.execution.stream_forward.fp8_prefill_sliced = null' "$TMP/enabled" > "$TMP/disabled"
for scenario in default separate verify_off quant_off legacy_norm disabled; do
    for rows in 6 8 9 10; do
        report=$TMP/enabled
        [[ $scenario != disabled ]] || report=$TMP/disabled
        expect_pass "producer_${scenario}_${rows}" bash "$PRODUCER" --validate-report "$scenario" "$report"
    done
done
for spec in \
    'missing_repetitions|del(.repetitions)' \
    'null_repetitions|.repetitions = [null,null]' \
    'different_repetitions|.repetitions[1].generated_token_ids[0] = 9' \
    'short_output|.repetitions[0].generated_token_ids = [1]' \
    'missing_selector|del(.execution.stream_forward.fp8_prefill_sliced.selected.fp8_a16_sliced_t16_w4s1)' \
    'zero_selector|.execution.stream_forward.fp8_prefill_sliced.selected.fp8_a16_sliced_t16_w4s1 = 0' \
    'negative_selector|.execution.stream_forward.fp8_prefill_sliced.selected.fp8_a16_sliced_t16_w4s1 = -1' \
    'wrong_path|.execution.fp8_prefill_sliced = .execution.stream_forward.fp8_prefill_sliced | del(.execution.stream_forward.fp8_prefill_sliced)'; do
    name=${spec%%|*}; filter=${spec#*|}
    jq "$filter" "$TMP/enabled" > "$TMP/mutant"
    expect_fail "producer_$name" bash "$PRODUCER" --validate-report default "$TMP/mutant"
done
expect_fail producer_disabled_nonzero bash "$PRODUCER" --validate-report disabled "$TMP/enabled"
jq 'del(.execution.stream_forward.fp8_prefill_sliced)' "$TMP/disabled" > "$TMP/mutant"
expect_fail producer_disabled_missing bash "$PRODUCER" --validate-report disabled "$TMP/mutant"
printf '{}\n{}\n' > "$TMP/mutant"
expect_fail producer_multiple_documents bash "$PRODUCER" --validate-report disabled "$TMP/mutant"
printf 'GDN_VALIDATION_FIXTURES_PASS\n'
