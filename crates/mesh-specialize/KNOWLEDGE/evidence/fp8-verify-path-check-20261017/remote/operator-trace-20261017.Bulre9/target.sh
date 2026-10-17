#!/usr/bin/env bash
set -uo pipefail
D=$(dirname "$(realpath "$0")")
R=/home/ndizazzo/dev/mesh/worktrees/fp8-verify-path-repaired-20261017.PoGKql
"$R/bundle/xtask" specialize fp8-verify-path-check --ptx "$R/bundle/probes.ptx" --device 0 --output "$D/device-result.json"
rc=$?
printf '%s\n' "$rc" > "$D/target.exit"
exit "$rc"
