#!/usr/bin/env bash
set -euo pipefail
root=/home/ndizazzo/dev/mesh/worktrees/selected-reference-linux-20261017.PWBYYi
fixture=/home/ndizazzo/dev/mesh/worktrees/same-operand-observation-20261017.2blOQe/depth1-off.json
exec > "$root/finalize.log" 2>&1
set -x
systemctl --user show ninfer-qwen38.service battlecity-comfy.service -p Id -p ActiveState -p SubState -p MainPID -p NRestarts -p ExecMainStartTimestamp > "$root/services-after.txt"
curl -fsS --max-time 10 http://127.0.0.1:1235/health > "$root/health-after.json"
sha256sum "$fixture" > "$root/fixture-after.sha256"
sha256sum "$root/runner/depth1-off.json" > "$root/fixture-copy-after.sha256"
diff -u "$root/services-before.txt" "$root/services-after.txt" > "$root/services.diff"
diff -u "$root/health-before.json" "$root/health-after.json" > "$root/health.diff"
diff -u "$root/fixture-before.sha256" "$root/fixture-after.sha256" > "$root/fixture.diff"
cd "$root/src"
sha256sum -c "$root/exported-source-before.sha256" > "$root/exported-source-after-check.txt"
cd "$root"
systemctl --user show selected-reference-PWBYYi.service -p Result -p ExecMainStatus -p ActiveState -p MemoryMax -p MemoryPeak -p PrivateDevices -p DevicePolicy -p Environment -p ExecStart > "$root/unit-after.txt"
rg --files --hidden -g '!src/**' -g '!target/**' -g '!retained-files.sha256' -0 | sort -z | xargs -0 sha256sum > "$root/retained-files.sha256"
