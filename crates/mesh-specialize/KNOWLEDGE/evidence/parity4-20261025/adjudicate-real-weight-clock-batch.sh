#!/usr/bin/env bash
# CPU-only replay after run-real-weight-clock-batch.sh completes. No inference.
set -euo pipefail
ROOT=${1:?usage: bash adjudicate-real-weight-clock-batch.sh COMPLETED_BATCH NEW_OUTPUT}
OUT=${2:?set a new output directory}
here=$(cd "$(dirname "$0")" && pwd)
[[ -d $ROOT && ! -e $OUT ]]
mkdir "$OUT"
: > "$OUT/reports.sha256"
for kv in bf16 fp8; do
    for graph in off auto; do
        for depth in 1 4; do
            for reuse in off on; do
                report="$ROOT/$kv-$graph-$depth-$reuse.json"
                jq -e --arg reuse "$reuse" --argjson depth "$depth" \
                    -f "$here/speculative-lifetime-admission.jq" "$report" >/dev/null
                jq -e --arg kv "$kv" --arg graph "$graph" '
                    .execution.stream_forward.kv_dtype==$kv and
                    (if $graph=="off" then .execution.stream_forward.decode_graph.mode=="off" and
                        .execution.stream_forward.verify_graph.mode=="off"
                     else .execution.stream_forward.verify_graph.launches>0 end)' "$report" >/dev/null
                sha256sum "$report" >> "$OUT/reports.sha256"
            done
            jq -e -s '.[0].prompt_token_ids==.[1].prompt_token_ids and
                .[0].executable_sha256==.[1].executable_sha256 and
                .[0].ptx_sha256==.[1].ptx_sha256 and
                .[0].repetitions[0].generated_token_ids==.[1].repetitions[0].generated_token_ids and
                .[0].repetitions[0].speculation.accepted_per_round==.[1].repetitions[0].speculation.accepted_per_round' \
                "$ROOT/$kv-$graph-$depth-off.json" "$ROOT/$kv-$graph-$depth-on.json" >/dev/null
        done
    done
done
jq -n '{schema:"speculative-lifetime-admission-v1",all_passed:true,configurations:16,
    warmups:16,measured_requests:32,inference_repeated:false,
    scope:"BF16/FP8 eager/auto depth1/4 fresh/reused16outputrequests; no EOS/draftgraph/tokenmode or final parity claim"}' > "$OUT/summary.json"
printf 'SPECULATIVE_LIFETIME_ADJUDICATION_PASS configurations=16 inference_repeated=false\n'
