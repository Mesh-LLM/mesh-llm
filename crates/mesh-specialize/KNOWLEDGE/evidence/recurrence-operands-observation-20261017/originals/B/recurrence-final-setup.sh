#!/usr/bin/env bash
set -euo pipefail
root=$(dirname "$(realpath "$0")")
mkdir "$root/src" "$root/baseline" "$root/tooling"
tar --warning=no-unknown-keyword -xf "$root/source.tar" -C "$root/src"
tar --warning=no-unknown-keyword -xf "$root/head.tar" -C "$root/baseline"
cp /home/ndizazzo/dev/mesh/worktrees/layer00-gdn-20261017.Op6pl1/tooling/rustup "$root/tooling/rustup"
chmod +x "$root/tooling/rustup"
bash -n "$root/recurrence-final-build.sh"
cd "$root/src"
sha256sum --quiet -c "$root/source.sha256"
xargs -0 chmod a-w < "$root/paths.nul"
code=0
diff -qr "$root/baseline" "$root/src" > "$root/head-source-delta.log" || code=$?
test "$code" -eq 1
sha256sum "$root"/*.tar "$root/worktree.diff" "$root/index.diff" "$root/source.sha256" "$root/recurrence-final-build.sh" "$root/recurrence-final-setup.sh" "$root/tooling/rustup" > "$root/installed-before-launch.sha256"
systemctl --user show ninfer-qwen38.service battlecity-comfy.service -p Id -p ActiveState -p SubState -p MainPID > "$root/services-before.txt"
curl --max-time 10 -sS -o "$root/health-before.body" -w '%{http_code}\n' http://127.0.0.1:1235/health > "$root/health-before.code"
test "$(< "$root/health-before.code")" = 200
