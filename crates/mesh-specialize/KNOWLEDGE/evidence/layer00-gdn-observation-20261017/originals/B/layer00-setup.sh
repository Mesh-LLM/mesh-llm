#!/usr/bin/env bash
set -euo pipefail
root=$(dirname "$(realpath "$0")")
mkdir "$root/src" "$root/baseline" "$root/tooling"
tar --warning=no-unknown-keyword -xf "$root/source.tar" -C "$root/src"
tar --warning=no-unknown-keyword --exclude='crates/mesh-specialize/src/kernels/cuda/stream_forward/verify_check/*' -xf "$root/source.tar" -C "$root/baseline"
tar -xf "$root/baseline-overrides.tar" -C "$root/baseline"
cp /home/ndizazzo/dev/mesh/worktrees/fp8-verify-path-repaired-20261017.PoGKql/tooling/rustup "$root/tooling/rustup"
chmod +x "$root/tooling/rustup"
bash -n "$root/layer00-build.sh"
sha256sum "$root/source.tar" "$root/baseline-overrides.tar" "$root/worktree.diff" "$root/layer00-build.sh" "$root/layer00-setup.sh" "$root/tooling/rustup" > "$root/installed-before-launch.sha256"
systemctl --user show ninfer-qwen38.service battlecity-comfy.service -p Id -p ActiveState -p SubState -p MainPID > "$root/services-before.txt"
curl --max-time 10 -sS -o "$root/health-before.body" -w '%{http_code}\n' http://127.0.0.1:1235/health > "$root/health-before.code"
unit=layer00-gdn-build-Op6pl1
printf '%s\n' "$unit" > "$root/unit.txt"
systemd-run --user --unit="$unit" -p MemoryMax=40G -p PrivateDevices=yes -p RemainAfterExit=yes /bin/bash "$root/layer00-build.sh" > "$root/launch.log" 2>&1
systemctl --user show "$unit" -p MemoryMax -p PrivateDevices -p ExecStart -p ActiveState > "$root/unit-start.txt"
tmux new-window -t carrack-runs -n layer00-build "bash -lc 'tail -F $root/build.log'"
cat "$root/unit-start.txt" "$root/launch.log"
