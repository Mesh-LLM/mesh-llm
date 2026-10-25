#!/usr/bin/env bash
# Deterministic preflight failures preserve a machine-readable incomplete verdict.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
root=$(mktemp -d)
trap 'rm -rf "$root"' EXIT
mkdir "$root/missing" "$root/relative"
rc=0
env -u OURS_XTASK -u PTX -u NINFER_XTASK -u EXPECTED_NINFER_HEAD -u NINFER_SOURCE_ROOT \
    bash "$here/run-parity.sh" "$root/missing" > "$root/missing.log" 2>&1 || rc=$?
[[ $rc == 2 ]]
jq -e '.complete==false and .verdict=="INCOMPLETE" and .exit_code==2' \
    "$root/missing/parity.json" >/dev/null
before=$(shasum -a 256 "$root/missing/parity.json")
rc=0
bash "$here/run-parity.sh" "$root/missing" > "$root/existing.log" 2>&1 || rc=$?
[[ $rc == 2 && $(shasum -a 256 "$root/missing/parity.json") == "$before" ]]
rc=0
OURS_XTASK=relative PTX=/unused NINFER_XTASK=/unused EXPECTED_NINFER_HEAD=invalid \
    NINFER_SOURCE_ROOT=/unused bash "$here/run-parity.sh" "$root/relative" \
    > "$root/relative.log" 2>&1 || rc=$?
[[ $rc == 2 ]]
jq -e '.complete==false and .verdict=="INCOMPLETE" and .exit_code==2' \
    "$root/relative/parity.json" >/dev/null
printf 'PARITY_RUNNER_PREFLIGHT_TESTS_PASS\n'
