#!/usr/bin/env bash
# Offline-safe report + semantic gate. OUT must contain samples.jsonl and cells.txt.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:?usage: report.sh OUT [REQUIRED_PAIRS]}
required=${2:-${REPS:-7}}
report_rc=0
python3 "$here/stats.py" report --jsonl "$out/samples.jsonl" --expect-cells "$out/cells.txt" \
  --out-md "$out/report.md" --out-json "$out/report.json" > "$out/report.log" 2>&1 || report_rc=$?
# A failed report must not leave a stale PASS report available to the gate.
if [[ $report_rc != 0 ]]; then
  jq -n --argjson rc "$report_rc" '{verdict:"FAIL",complete:false,report_rc:$rc}' > "$out/gate.json"
  exit "$report_rc"
fi
python3 "$here/report_gate.py" --report "$out/report.json" --samples "$out/samples.jsonl" \
  --expect-cells "$out/cells.txt" --required-pairs "$required" --out "$out/gate.json"
