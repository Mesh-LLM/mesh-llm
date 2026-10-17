#!/usr/bin/env bash
set -euo pipefail
root=$(dirname "$(realpath "$0")")
exec > "$root/setup.log" 2>&1
trap 'printf "%s\n" "$?" > "$root/setup.exit"' EXIT
mkdir "$root/src" "$root/baseline" "$root/tooling" "$root/reference-recipe"
tar --warning=no-unknown-keyword -xzf "$root/source.tar.gz" -C "$root/src"
tar --warning=no-unknown-keyword -xzf "$root/head.tar.gz" -C "$root/baseline"
prior=/home/ndizazzo/dev/mesh/worktrees/same-operand-recurrence-20261017.sVj7Be
cp "$prior/build.sh" "$prior/setup.sh" "$prior/snapshot.sh" "$prior/launch-receipt.txt" "$root/reference-recipe/"
cp "$prior/tooling/rustup" "$root/tooling/rustup"
chmod +x "$root/tooling/rustup"
bash -n "$root/build.sh"
cd "$root/src"
sha256sum --quiet -c "$root/local-before.sha256"
find . -type f -print0 | sort -z > "$root/paths.nul"
xargs -0 sha256sum < "$root/paths.nul" > "$root/source-before.sha256"
xargs -0 chmod a-w < "$root/paths.nul"
code=0
diff -qr "$root/baseline" "$root/src" > "$root/head-source-delta.log" || code=$?
test "$code" = 1
sha256sum "$root"/*.sh "$root"/*.tar.gz "$root"/*.diff "$root/tooling/rustup" > "$root/installed-before-launch.sha256"
systemctl --user show ninfer-qwen38.service battlecity-comfy.service -p Id -p ActiveState -p SubState -p MainPID > "$root/services-before.txt"
curl --max-time 10 -sS -o "$root/health-before.body" -w '%{http_code}\n' http://127.0.0.1:1235/health > "$root/health-before.code"
