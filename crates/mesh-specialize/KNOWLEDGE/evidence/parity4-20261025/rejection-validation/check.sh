#!/usr/bin/env bash
# Admission of one native boundary report as a full-depth rejection witness.
set -euo pipefail

if [[ $# != 2 || ! -f $1 || ! -r $1 || ! -f $2 || ! -r $2 ]]; then
    printf 'usage: bash check.sh REPORT EXPECTED_SINGLE_CASE_JSON\n' >&2
    exit 2
fi
report=$1
expected=$2

if ! jq -e -s --slurpfile expected "$expected" '
    def uint($max):
        type == "number" and . >= 0 and . <= $max and floor == .;

    def continuation($request):
        . as $c |
        ($request.tokens | length) as $prompt |
        ($request.depth) as $depth |
        ($request.output_tokens) as $budget |
        type == "object" and
        .stopped == false and .discarded_after_stop == 0 and
        (.ordinary_ids | type == "array" and length == $budget and
            all(.[]; uint(4294967295))) and
        .ordinary_ids == .speculative_ids and
        (.rounds | type == "array" and length > 0) and
        (.accepted | type == "array" and length == ($c.rounds | length)) and
        ([.rounds[].accepted] == .accepted) and
        (reduce range(0; .rounds | length) as $i
            ({ok:true, base:$prompt, remaining:($budget - 1), witness:false};
             . as $state | $c.rounds[$i] as $round |
             ([$depth, ($state.remaining - 1)] | min) as $proposals |
             if ($round | type) != "object" or
                ($round.base | uint(262144) | not) or
                ($round.proposals | uint(4) | not) or
                ($round.accepted | uint(4) | not) then
                 .ok = false
             else
                 ($state.base + $round.accepted + 1) as $end |
                 ([{round:$i, phase:"Verify",
                    target:($state.base + $round.proposals + 1), draft:$state.base}] +
                  (if $round.proposals > 0 then
                     [{round:$i, phase:"Fold", target:$end, draft:$state.base},
                      {round:$i, phase:"Teacher", target:$end, draft:$end}]
                   else [] end)) as $observed |
                 .ok = (.ok and $state.remaining > 0 and
                     $round.base == $state.base and
                     $round.proposals == $proposals and
                     $round.accepted <= $round.proposals and
                     $round.observed == $observed) |
                 .witness = (.witness or
                     ($round.proposals == $depth and
                      $round.accepted < $round.proposals)) |
                 .base = $end |
                 .remaining -= ($round.accepted + 1)
             end) |
         .ok and .remaining == 0 and .witness);

    length == 1 and ($expected | length) == 1 and
    ($expected[0] | type == "array" and length == 1) and
    .[0] as $receipt |
    $receipt.schema == "prefill-boundary-v2" and
    $receipt.claim == "phase-b-evidence-only" and
    $receipt.all_passed == true and $receipt.error == null and
    ($receipt.request | type == "object") and
    ($receipt.request | del(.tokens)) ==
        ($expected[0][0] | del(.prompt_tokens)) and
    ($expected[0][0].prompt_tokens | uint(262144) and . > 0) and
    ($receipt.request.tokens | type == "array" and
        length == $expected[0][0].prompt_tokens and
        all(.[]; uint(4294967295))) and
    ($receipt.request.output_tokens | uint(256) and . >= 2) and
    ($receipt.request.depth == 1 or $receipt.request.depth == 4) and
    ($receipt.request.capacity | uint(262144) and . > 0) and
    (($receipt.request.tokens | length) + $receipt.request.output_tokens - 1 +
        $receipt.request.depth + 1 <= $receipt.request.capacity) and
    ($receipt.request.chunk_rows == 512 or $receipt.request.chunk_rows == 2048) and
    (["fresh","retained","fused","retained_fused"] |
        index($receipt.request.path) != null) and
    (["off","auto"] | index($receipt.request.graph) != null) and
    (["bf16","fp8"] | index($receipt.request.kv) != null) and
    $receipt.request.failure == "none" and
    $receipt.request.stop_tokens == [] and
    $receipt.run.failure == null and $receipt.skip.failure == null and
    ($receipt.run.continuation | continuation($receipt.request)) and
    ($receipt.skip.continuation | continuation($receipt.request)) and
    $receipt.run.continuation.ordinary_ids ==
        $receipt.skip.continuation.ordinary_ids and
    $receipt.run.continuation.rounds ==
        $receipt.skip.continuation.rounds
' "$report" >/dev/null; then
    printf 'rejection witness rejected: %s\n' "$report" >&2
    exit 1
fi

printf 'rejection witness accepted: %s\n' "$report"
