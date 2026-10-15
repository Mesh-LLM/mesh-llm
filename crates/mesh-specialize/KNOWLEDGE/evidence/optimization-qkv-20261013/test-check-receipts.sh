#!/usr/bin/env bash
set -euo pipefail
[[ $# == 1 && -d $1 ]] || { printf 'usage: %s EXTRACTED_ROOT\n' "$0" >&2; exit 2; }
root=$(realpath "$1")
checker=$(dirname "${BASH_SOURCE[0]}")/check-receipts.sh
temp=$(mktemp -d "${TMPDIR:-/tmp}/qkv-receipt-tests.XXXXXX")
trap 'rm -rf "$temp"' EXIT
expect_exit() {
  local expected=$1 source=$2 output=$3 rc=0
  bash "$checker" "$source" "$output" || rc=$?
  [[ $rc == "$expected" ]] || { printf 'expected exit %s, observed %s\n' "$expected" "$rc" >&2; exit 1; }
}
expect_exit 3 "$root" "$temp/complete-bounded-check.json"
jq -e '.qualification == "INCOMPLETE" and .identity_pairs_verified == 18 and
  .racecheck == "INCOMPLETE" and .timing_pairs == 0 and .default_promotion == false' \
  "$temp/complete-bounded-check.json" >/dev/null
printf 'PASS immutable archive remains incomplete\n'
mutate_json() {
  local name=$1 relative=$2 expression=$3 fixture=$temp/$1
  mkdir -p "$fixture/qkv-qualification-b"
  ln -s "$root/evidence" "$fixture/evidence"
  ln -s "$root/qkv-recovery-20261013.iVvqSz" "$fixture/qkv-recovery-20261013.iVvqSz"
  for file in "$root/qkv-qualification-b/"*; do
    ln -s "$file" "$fixture/qkv-qualification-b/$(basename "$file")"
  done
  jq "$expression" "$root/$relative" > "$fixture/replacement.json"
  mv -f "$fixture/replacement.json" "$fixture/$relative"
  expect_exit 1 "$fixture" "$temp/$name.json"
  [[ ! -e $temp/$name.json ]]
  printf 'PASS %s rejected\n' "$name"
}
mutate_json child-failure qkv-qualification-b/identity-9.off.run.json '.rc = 11'
mutate_json wrong-input-hash qkv-qualification-b/identity-9.off.run.json '.input_sha256 = "wrong"'
mutate_json wrong-capacity qkv-qualification-b/identity-9.off.json '.configured_capacity = 767'
mutate_json poisoned-cursor qkv-qualification-b/identity-9.off.json '.repetitions[0].cursor_poisoned = true'
mutate_json changed-token qkv-qualification-b/identity-9.on.json '.repetitions[0].generated_token_ids[0] += 1'
mutate_json wrong-ptx qkv-qualification-b/identity-9.on.json '.ptx_sha256 = "wrong"'
mutate_json wrong-model qkv-qualification-b/identity-9.on.json '.model_source.source_sha256 = "wrong"'
mutate_json no-graph-replay qkv-qualification-b/identity-9.on.json '.execution.stream_forward.decode_graph.replays = 0'
mutate_json sanitizer-filter qkv-qualification-b/san-memcheck-auto.run.json '.argv += ["--kernel-name", "subset"]'
mutate_json sanitizer-child-failure qkv-qualification-b/san-synccheck-auto.run.json '.rc = 11'
mutate_json no-triple-dispatch qkv-qualification-b/profile-512.on.json \
  'walk(if type == "object" and .kernel? == "fp8_a8_prefill_tma_mxf8_triple" then .count = 0 else . end)'
fixture=$temp/positive-sanitizer-summary
mkdir -p "$fixture/qkv-qualification-b"
ln -s "$root/evidence" "$fixture/evidence"
ln -s "$root/qkv-recovery-20261013.iVvqSz" "$fixture/qkv-recovery-20261013.iVvqSz"
for file in "$root/qkv-qualification-b/"*; do
  ln -s "$file" "$fixture/qkv-qualification-b/$(basename "$file")"
done
{ cp "$root/qkv-qualification-b/san-memcheck-auto.log" "$fixture/replacement.log";
  printf '\n========= ERROR SUMMARY: 1 error\n' >> "$fixture/replacement.log"; }
mv -f "$fixture/replacement.log" "$fixture/qkv-qualification-b/san-memcheck-auto.log"
expect_exit 1 "$fixture" "$temp/positive-sanitizer-summary.json"
[[ ! -e $temp/positive-sanitizer-summary.json ]]
printf 'PASS positive sanitizer summary rejected\n'
