#!/usr/bin/env bash
set -euo pipefail
root=/home/ndizazzo/dev/mesh/worktrees/selected-reference-linux-20261017.PWBYYi
cd "$root"
printf '%s\n' '{"status":"BLOCKED_DEPENDENCY","reference_tests":{"passed":21,"failed":0,"filtered":1369,"exit":0},"driver_build_exit":101,"negative_checks":"NOTRUN","comparison_status":"NOTRUN","planned_comparisons":20,"executed_comparisons":0,"planned_words":6481920,"compared_words":0,"planned_bytes":25657344,"compared_bytes":0,"reason":"Unchanged driver Cargo.lock pins serde_json 1.0.154; offline cache offers 1.0.151 only. No dependency changes or retry.","scope":"Linux x86_64 CPU prerequisite incomplete; no fixture arithmetic qualification or model/recovery/performance claim"}' > outcome.json
rg --files target/debug/deps | while IFS= read -r path; do
    case "$path" in
        target/debug/deps/mesh_specialize-*)
            if test -x "$path" && test -f "$path"; then sha256sum "$path"; fi
            ;;
    esac
done > reference-test-executable.sha256
sha256sum -c source-driver-before.sha256 > source-driver-integrity.txt
sha256sum runner/depth1-off.json > input-final.sha256
rg --files --hidden -g '!src/**' -g '!target/**' -g '!retained-files.sha256' -0 | sort -z | xargs -0 sha256sum > retained-files.sha256
