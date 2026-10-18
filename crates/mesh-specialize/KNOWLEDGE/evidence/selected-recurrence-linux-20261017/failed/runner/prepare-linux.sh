#!/usr/bin/env bash
set -euo pipefail
root=/home/ndizazzo/dev/mesh/worktrees/selected-reference-linux-20261017.PWBYYi
fixture=/home/ndizazzo/dev/mesh/worktrees/same-operand-observation-20261017.2blOQe/depth1-off.json
exec > "$root/prepare.log" 2>&1
set -x
trap 'printf "prepare_exit=%s\n" "$?" >> "$root/exit-codes.txt"' EXIT
systemctl --user show ninfer-qwen38.service battlecity-comfy.service -p Id -p ActiveState -p SubState -p MainPID -p NRestarts -p ExecMainStartTimestamp > "$root/services-before.txt"
curl -fsS --max-time 10 http://127.0.0.1:1235/health > "$root/health-before.json"
sha256sum "$fixture" > "$root/fixture-before.sha256"
test "$(stat -c %s "$fixture")" = 54350651
printf 'fe173c56746b4246eaf3ce99638eb8a8b46ec3dece90393e99939006f507610e  %s\n' "$fixture" | sha256sum -c -
cp "$fixture" "$root/runner/depth1-off.json"
sha256sum "$root/runner/depth1-off.json" > "$root/fixture-copy.sha256"
cd "$root/src"
rg --files --hidden -g '!.git' -0 | sort -z | xargs -0 sha256sum > "$root/exported-source-before.sha256"
printf '%s\n' 44812b6570920be5d019f7457e421686bc470c81 > "$root/committed-head.txt"
