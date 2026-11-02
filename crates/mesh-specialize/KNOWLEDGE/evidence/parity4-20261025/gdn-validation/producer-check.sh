#!/usr/bin/env bash
# Route-selection and repeatability checks, not a replacement for numerical quality.
set -euo pipefail
validate_report() {
    local scenario=$1 report=$2
    jq -se --arg scenario "$scenario" '
        length == 1 and (.[0] |
            (.repetitions | type == "array" and length == 2) and
            all(.repetitions[];
                .generated_token_ids | type == "array" and length == 4 and
                all(.[]; type == "number" and isfinite and . >= 0 and floor == .)) and
            .repetitions[0].generated_token_ids == .repetitions[1].generated_token_ids and
            (.execution.stream_forward | type == "object" and has("fp8_prefill_sliced")) and
            (if $scenario == "disabled" then
                .execution.stream_forward.fp8_prefill_sliced == null
             else
                .execution.stream_forward.fp8_prefill_sliced.selected.fp8_a16_sliced_t16_w4s1 |
                    type == "number" and isfinite and floor == . and . > 0
             end))
    ' "$report" > /dev/null
}
[[ ${1:-} == --validate-report && $# == 3 ]] || {
    printf 'usage: %s --validate-report scenario report\n' "$0" >&2
    exit 2
}
case "$2" in default|separate|verify_off|quant_off|legacy_norm|disabled) ;; *) exit 2 ;; esac
validate_report "$2" "$3"
