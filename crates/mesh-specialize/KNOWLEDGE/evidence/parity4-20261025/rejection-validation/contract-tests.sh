#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/rejection-validation.XXXXXX")
trap 'rm -rf "$tmp"' EXIT

jq -n '[
    {prompt_tokens:2,chunk_rows:2048,capacity:32,output_tokens:6,
     path:"fresh",depth:4,graph:"off",kv:"bf16",stop_tokens:[],failure:"none"}
]' > "$tmp/expected.json"

# Project the fields consumed by this checker. These are synthetic admission
# fixtures, not native executions or complete native state receipts.
jq -n --slurpfile e "$tmp/expected.json" '
    {ordinary_ids:[10,11,12,13,14,15],
     speculative_ids:[10,11,12,13,14,15],stopped:false,
     discarded_after_stop:0,accepted:[2,1],
     rounds:[
       {base:2,proposals:4,accepted:2,observed:[
         {round:0,phase:"Verify",target:7,draft:2},
         {round:0,phase:"Fold",target:5,draft:2},
         {round:0,phase:"Teacher",target:5,draft:5}]},
       {base:5,proposals:1,accepted:1,observed:[
         {round:1,phase:"Verify",target:7,draft:5},
         {round:1,phase:"Fold",target:7,draft:5},
         {round:1,phase:"Teacher",target:7,draft:7}]}]} as $c |
    {schema:"prefill-boundary-v2",claim:"phase-b-evidence-only",
     all_passed:true,error:null,
     request:($e[0][0] | del(.prompt_tokens) + {tokens:[1,2]}),
     run:{failure:null,continuation:$c},
     skip:{failure:null,continuation:$c}}
' > "$tmp/positive.json"

accept() {
    bash "$here/check.sh" "$1" "$tmp/expected.json" >/dev/null
}
reject() {
    if bash "$here/check.sh" "$1" "$tmp/expected.json" >/dev/null 2>&1; then
        printf 'unexpected acceptance: %s\n' "$1" >&2
        exit 1
    fi
}

accept "$tmp/positive.json"
# Binding the report before the boolean chain must not admit multiple documents
# or malformed expected-case envelopes.
printf '\n' >> "$tmp/positive.json"
cp "$tmp/positive.json" "$tmp/multiple-reports.json"
printf '{}\n' >> "$tmp/multiple-reports.json"
reject "$tmp/multiple-reports.json"
printf '[]\n' > "$tmp/empty-expected.json"
if bash "$here/check.sh" "$tmp/positive.json" "$tmp/empty-expected.json" >/dev/null 2>&1; then
    printf 'unexpected acceptance: empty expected cases\n' >&2; exit 1
fi
jq '. + .' "$tmp/expected.json" > "$tmp/multiple-expected.json"
if bash "$here/check.sh" "$tmp/positive.json" "$tmp/multiple-expected.json" >/dev/null 2>&1; then
    printf 'unexpected acceptance: multiple expected cases\n' >&2; exit 1
fi
jq -s '.[0], .[0]' "$tmp/expected.json" > "$tmp/multiple-expected-documents.json"
if bash "$here/check.sh" "$tmp/positive.json" "$tmp/multiple-expected-documents.json" >/dev/null 2>&1; then
    printf 'unexpected acceptance: multiple expected documents\n' >&2; exit 1
fi
jq '.run.continuation.rounds[0].observed[0].target += 1' "$tmp/positive.json" > "$tmp/wrong-cursor.json"
reject "$tmp/wrong-cursor.json"
jq '.skip.continuation.rounds[0].accepted=1' "$tmp/positive.json" > "$tmp/unequal-rounds.json"
reject "$tmp/unequal-rounds.json"
jq '
  .run.continuation |= (
    .accepted=[4] | .rounds=[{base:2,proposals:4,accepted:4,observed:[
      {round:0,phase:"Verify",target:7,draft:2},
      {round:0,phase:"Fold",target:7,draft:2},
      {round:0,phase:"Teacher",target:7,draft:7}]}]) |
  .skip.continuation=.run.continuation
' "$tmp/positive.json" > "$tmp/all-accepted.json"
reject "$tmp/all-accepted.json"

jq 'del(.run.continuation.rounds[0].accepted)' "$tmp/positive.json" > "$tmp/missing.json"
reject "$tmp/missing.json"
jq '.run.continuation.rounds[0].accepted="2"' "$tmp/positive.json" > "$tmp/string.json"
reject "$tmp/string.json"
jq '.run.continuation.rounds[0].accepted=1.5' "$tmp/positive.json" > "$tmp/fraction.json"
reject "$tmp/fraction.json"
jq '.run.continuation.rounds[0].accepted=5' "$tmp/positive.json" > "$tmp/bounds.json"
reject "$tmp/bounds.json"
jq '.run.continuation.stopped=true' "$tmp/positive.json" > "$tmp/eos.json"
reject "$tmp/eos.json"
jq '.request.stop_tokens=[9]' "$tmp/positive.json" > "$tmp/stop-set.json"
reject "$tmp/stop-set.json"
jq '.all_passed=false' "$tmp/positive.json" > "$tmp/native-failure.json"
reject "$tmp/native-failure.json"
jq '.request.kv="fp8"' "$tmp/positive.json" > "$tmp/identity.json"
reject "$tmp/identity.json"

# A valid shorter request can reject only in a shortened tail. It must not
# satisfy the full-depth witness required by this checker.
jq '.[0].output_tokens=4' "$tmp/expected.json" > "$tmp/tail-expected.json"
jq '
  .request.output_tokens=4 |
  .run.continuation |= (
    .ordinary_ids=[10,11,12,13] | .speculative_ids=.ordinary_ids |
    .accepted=[1,0] | .rounds=[
      {base:2,proposals:2,accepted:1,observed:[
        {round:0,phase:"Verify",target:5,draft:2},
        {round:0,phase:"Fold",target:4,draft:2},
        {round:0,phase:"Teacher",target:4,draft:4}]},
      {base:4,proposals:0,accepted:0,observed:[
        {round:1,phase:"Verify",target:5,draft:4}]}]) |
  .skip.continuation=.run.continuation
' "$tmp/positive.json" > "$tmp/tail.json"
if bash "$here/check.sh" "$tmp/tail.json" "$tmp/tail-expected.json" >/dev/null 2>&1; then
    printf 'unexpected acceptance: shortened tail\n' >&2
    exit 1
fi
printf 'rejection-validation contract tests passed\n'
