#!/usr/bin/env bash
set -uo pipefail
D=$(dirname "$(realpath "$0")")
unit=fp8-verify-operator-$(date +%s)
printf '%s\n' "$unit" > "$D/unit.txt"
systemd-run --user --unit="$unit" --wait --pipe -p MemoryMax=48G -p MemorySwapMax=8G -p MemoryHigh=8G -p TimeoutStopSec=240 -p KillMode=mixed /bin/bash "$D/run.sh" > "$D/service-console.log" 2>&1
rc=$?
printf '%s\n' "$rc" > "$D/service.exit"
systemctl --user show "$unit" -p Result -p ExecMainCode -p ExecMainStatus -p MemoryMax -p MemoryHigh -p MemorySwapMax > "$D/unit-terminal.txt"
journalctl --user -u "$unit" --no-pager > "$D/unit-journal.log"
printf '%s\n' 'Full per-sample decoded K/V readbacks, about 160MiB, run outside events and may perturb cache/thermal conditions. No CI, model gain, fallback, inference, or sanitizer qualification follows.' > "$D/limitations.txt"
touch "$D/finished"
find "$D" -type f ! -name manifest.sha256 -print0 | sort -z | xargs -0 sha256sum > "$D/manifest.sha256"
