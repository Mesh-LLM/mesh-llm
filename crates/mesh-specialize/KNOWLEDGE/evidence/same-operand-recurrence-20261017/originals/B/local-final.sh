#!/usr/bin/env bash
set -euo pipefail
out=$(dirname "$0")
export GIT_MASTER=1 GIT_OPTIONAL_LOCKS=0
xargs -0 shasum -a 256 < "$out/source-paths.nul" > "$out/local-final.sha256"
diff -u "$out/local-before.sha256" "$out/local-final.sha256" > "$out/local-source-preserved.diff"
git status --short > "$out/status-final.txt"
git diff --cached --binary > "$out/index-final.diff"
diff -u "$out/index.diff" "$out/index-final.diff" > "$out/index-preserved.diff"
diff -u "$out/status-before.txt" "$out/status-final.txt" > "$out/status-preserved.diff"
cat "$out/worktree.diff" "$out/untracked.diff" > "$out/full-input-delta.diff"
shasum -a 256 "$out/full-input-delta.diff" "$out/local-final.sha256" > "$out/local-final-receipt.sha256"
