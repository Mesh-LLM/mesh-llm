#!/usr/bin/env bash
# CPU-only adjudication of the completed partition. Never repeats inference.
set -euo pipefail
ROOT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
PRIOR=/data/parity4-evidence-20261025/combined-shared-boundaries
OUT=/data/parity4-evidence-20261025/combined-boundary-admission-recovery
FILTER="$ROOT/inputs/combined-boundary-admission.jq"
mkdir "$OUT"
jq -e '.all_passed==true and .cases==56' "$PRIOR/bf16-off/summary.json" >/dev/null
sha256sum "$FILTER" "$0" "$PRIOR/inputs.sha256" "$PRIOR/bf16-off/summary.json" > "$OUT/inputs.sha256"
reports=("$PRIOR/bf16-off"/case-*.json)
[[ ${#reports[@]} == 56 ]]
for report in "${reports[@]}"; do
    jq -e -f "$FILTER" "$report" >/dev/null
    sha256sum "$report" >> "$OUT/reports.sha256"
done
jq -s -e '
    length==56 and ([.[].request.tokens|length]|unique)==[1,2047,2048,2049,4096,8192,32767] and
    ([.[].request.path]|unique)==["fresh","fused","retained","retained_fused"] and
    ([.[].request.depth]|unique)==[1,4] and
    ([.[]|[.request.path,(.request.tokens|length),.request.depth]]|unique|length)==56 and
    all(.[];.request.kv=="bf16" and .request.graph=="off" and
        .request.capacity==40960 and .request.chunk_rows==2048 and
        .request.output_tokens==(if (.request.tokens|length)>=8192 then 256 else 16 end))' \
    "${reports[@]}" >/dev/null
jq -n '{schema:"combined-boundary-admission-recovery-v1",partition:"bf16-off",cases:56,
    all_passed:true,original_runner_exit:5,inference_repeated:false,
    failure:"adjudicator iterated a null pre-initialization draft snapshot",
    full_matrix_complete:false,remaining_partitions:["bf16-auto","fp8-off","fp8-auto"]}' > "$OUT/summary.json"
printf 'COMBINED_BOUNDARY_ADMISSION_RECOVERED cases=56 no_inference_repeated=true\n'
