#!/usr/bin/env bash

set -euo pipefail

script="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/check-release-readiness.sh"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
export GITHUB_OUTPUT="$tmp/outputs"

if "$script" v0.81.0 false > "$tmp/log"; then
    echo "Stable release unexpectedly passed readiness" >&2
    exit 1
fi
grep -q '^::error::' "$tmp/log"
test ! -e "$GITHUB_OUTPUT"

"$script" v0.81.0-rc.1 false > "$tmp/log"
grep -q '^::warning::' "$tmp/log"
diff -u <(printf '%s\n' tag=v0.81.0-rc.1 version=0.81.0-rc.1 prerelease=true) "$GITHUB_OUTPUT"

: > "$GITHUB_OUTPUT"
"$script" 0.81.0 true > "$tmp/log"
grep -q '^::warning::' "$tmp/log"
diff -u <(printf '%s\n' tag=v0.81.0 version=0.81.0 prerelease=false) "$GITHUB_OUTPUT"

: > "$GITHUB_OUTPUT"
if "$script" v0.81-rc.1 false > "$tmp/log" 2>&1; then
    echo "Invalid version unexpectedly passed readiness" >&2
    exit 1
fi
grep -q '^Invalid release version:' "$tmp/log"
test ! -s "$GITHUB_OUTPUT"
