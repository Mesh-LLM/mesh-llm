#!/usr/bin/env bash
set -euo pipefail
root=$(dirname "$(realpath "$0")")
mkdir "$root/src" "$root/baseline" "$root/tooling" "$root/reference-recipe"
tar --warning=no-unknown-keyword -xf "$root/head.tar" -C "$root/baseline"
tar --warning=no-unknown-keyword -xf "$root/head.tar" -C "$root/src"
tar --warning=no-unknown-keyword -xf "$root/overlay.tar" -C "$root/src"
reference=/home/ndizazzo/dev/mesh/worktrees/recurrence-operands-final-20261017.Rmvpd7
cp "$reference"/recurrence-final-{setup,build,receipt}.sh "$root/reference-recipe/"
cp "$reference/tooling/rustup" "$root/tooling/rustup"
chmod +x "$root/tooling/rustup"
bash -n "$root/build.sh"
cd "$root/src"
sha256sum --quiet -c "$root/owned-before.sha256"
find . -type f -print0 | sort -z > "$root/paths.nul"
xargs -0 sha256sum < "$root/paths.nul" > "$root/source.sha256"
xargs -0 chmod a-w < "$root/paths.nul"
code=0
diff -qr "$root/baseline" "$root/src" > "$root/head-source-delta.log" || code=$?
test "$code" = 1
sha256sum "$root"/*.tar "$root"/*.sh "$root"/*.sha256 "$root/tooling/rustup" "$root/reference-recipe/"* > "$root/installed-before-launch.sha256"
systemctl --user show ninfer-qwen38.service battlecity-comfy.service -p Id -p ActiveState -p SubState -p MainPID > "$root/services-before.txt"
test "$(systemctl --user is-active ninfer-qwen38.service)" = active
test "$(systemctl --user is-active battlecity-comfy.service || true)" = inactive
curl --max-time 10 -sS -o "$root/health-before.body" -w '%{http_code}\n' http://127.0.0.1:1235/health > "$root/health-before.code"
test "$(< "$root/health-before.code")" = 200
