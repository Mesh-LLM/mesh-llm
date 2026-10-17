#!/usr/bin/env bash
set -euo pipefail
root=$(dirname "$(realpath "$0")")
exec > "$root/setup.log" 2>&1
trap 'printf "%s\n" "$?" > "$root/setup.exit"' EXIT
mkdir "$root/src" "$root/baseline" "$root/tooling"
tar --warning=no-unknown-keyword -xf "$root/source.tar" -C "$root/src"
tar --warning=no-unknown-keyword -xf "$root/head.tar" -C "$root/baseline"
cp /home/ndizazzo/dev/mesh/worktrees/same-operand-repaired-20261017.fCj7Wq/tooling/rustup "$root/tooling/rustup"
chmod +x "$root/tooling/rustup"
bash -n "$root/normalization-build.sh"
cd "$root/src"
sha256sum --quiet -c "$root/source-before.sha256"
xargs -0 chmod a-w < "$root/paths.nul"
diff -qr "$root/baseline" "$root/src" > "$root/head-source-delta.log" || test "$?" = 1
sha256sum "$root"/*.sh "$root"/*.tar "$root"/*.diff "$root/tooling/rustup" > "$root/installed-before-launch.sha256"
systemctl --user show ninfer-qwen38.service battlecity-comfy.service -p Id -p ActiveState -p SubState -p MainPID > "$root/services-before.txt"
curl --max-time 10 -sS -o "$root/health-before.body" -w '%{http_code}\n' http://127.0.0.1:1235/health > "$root/health-before.code"
test "$(cat "$root/health-before.code")" = 200
test "$(systemctl --user is-active ninfer-qwen38.service)" = active
test "$(systemctl --user is-active battlecity-comfy.service || true)" = inactive
