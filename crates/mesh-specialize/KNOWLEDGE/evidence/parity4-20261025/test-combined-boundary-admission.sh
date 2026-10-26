#!/usr/bin/env bash
# Replay a real null-draft receipt and reject altered machine-consumed evidence.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
report=${1:?usage: bash test-combined-boundary-admission.sh REAL_CASE_JSON}
filter="$here/combined-boundary-admission.jq"
jq -e '.run.boundaries[0].draft==null and .skip.boundaries[0].draft==null and
    .skip.boundaries[1].draft!=null' "$report" >/dev/null
jq -e -f "$filter" "$report" >/dev/null
for mutation in \
    '.skip.boundaries[0].draft=.skip.boundaries[1].draft' \
    '.skip.boundaries[0].hidden.sha256=("0"*64)' \
    '.run.continuation.speculative_ids=[]' \
    '.execution.canonical_target.shared_down_enqueues=0' \
    '.execution.canonical_target.shared_swiglu_enqueues=0'; do
    if jq "$mutation" "$report" | jq -e -f "$filter" >/dev/null; then
        printf 'changed boundary evidence was admitted\n' >&2
        exit 1
    fi
done
printf 'COMBINED_BOUNDARY_ADMISSION_TEST_PASS rejected_mutations=5\n'
