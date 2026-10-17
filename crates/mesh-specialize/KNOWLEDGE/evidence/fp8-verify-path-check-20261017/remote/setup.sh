#!/usr/bin/env bash
set -euo pipefail
R=$(dirname "$(realpath "$0")")
OLD=/home/ndizazzo/dev/mesh/worktrees/fp8-verify-path-20261017.Wj0GmA
mkdir "$R/src" "$R/bundle" "$R/tooling"
tar --warning=no-unknown-keyword -xf "$R/source.tar" -C "$R/src"
cp "$OLD/tooling/rustup" "$R/tooling/rustup"
chmod +x "$R/tooling/rustup"
bash -n "$R/build.sh"
sha256sum "$OLD"/{build.sh,finalize.sh,result.json,receipt.sha256,build.exit,build-tests.exit,task.exit,clippy.log,broader-validation-check.log} > "$R/old-evidence.sha256"
sha256sum "$R/build.sh" "$R/setup.sh" "$R/tooling/rustup" "$R/source.tar" > "$R/installed-before-launch.sha256"
UNIT=fp8-repaired-build-$(basename "$R" | cut -d . -f2)
printf '%s\n' "$UNIT" > "$R/unit.txt"
systemd-run --user --unit="$UNIT" --property=MemoryMax=40G --property=PrivateDevices=yes --property=RemainAfterExit=yes /bin/bash "$R/build.sh" > "$R/launch.log" 2>&1
systemctl --user show "$UNIT" -p MemoryMax -p PrivateDevices -p ExecStart -p ActiveState > "$R/unit-start.txt"
cat "$R/unit-start.txt" "$R/launch.log"
