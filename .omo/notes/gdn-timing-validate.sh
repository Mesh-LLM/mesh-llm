#!/usr/bin/env bash
# Validate raw paired evidence without changing the running benchmark script.
set -euo pipefail
OUT=${1:?timing evidence directory}
for kv in bf16 fp8; do
    for rows in 5 6 7 8 9 10 11; do
        for pair in 0 1 2; do
            jq -en --argjson rows "$rows" \
                --slurpfile control "$OUT/$kv-$rows-$pair-control.json" \
                --slurpfile candidate "$OUT/$kv-$rows-$pair-candidate.json" '
                def ids($n): type == "array" and length == $n and
                    all(.[]; type == "number" and isfinite and . >= 0 and floor == .);
                ($control | length == 1) and ($candidate | length == 1) and
                ([$control[0], $candidate[0]] as $arms |
                all($arms[];
                    (.repetitions | type == "array" and length == 3) and
                    all(.repetitions[];
                        (.prefill_seconds | type == "number" and . > 0 and isfinite) and
                        (.input_token_ids | ids($rows)) and
                        (.generated_token_ids | ids(32)))) and
                all(range(0; 3); . as $i |
                    $control[0].repetitions[$i].input_token_ids ==
                        $candidate[0].repetitions[$i].input_token_ids and
                    $control[0].repetitions[$i].input_token_ids ==
                        $control[0].repetitions[0].input_token_ids and
                    (if $rows == 5 or $rows == 11 then
                        $control[0].repetitions[$i].generated_token_ids ==
                            $candidate[0].repetitions[$i].generated_token_ids
                     else true end)))
            ' > /dev/null
        done
    done
done
printf 'GDN_TIMING_CONTRACT_PASS pairs=42 boundary_pairs=12\n'
