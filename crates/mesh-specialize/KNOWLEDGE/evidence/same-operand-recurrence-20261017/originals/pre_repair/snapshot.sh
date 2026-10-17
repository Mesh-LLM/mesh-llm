#!/usr/bin/env bash
set -euo pipefail
out=$(dirname "$(realpath "$0")")
export GIT_MASTER=1 GIT_OPTIONAL_LOCKS=0
git rev-parse HEAD > "$out/head.txt"
test "$(cat "$out/head.txt")" = cda6001d423d7928491233d75df4bdc3da500504
git status --short > "$out/status-before.txt"
git diff --binary > "$out/worktree.diff"
git diff --cached --binary > "$out/index.diff"
base=crates/mesh-specialize/src/kernels/cuda/stream_forward/verify_check
printf '%s\n' "$base/layer00_diagnostic.rs" "$base/layer00_diagnostic/report.rs" crates/mesh-specialize/src/kernels/stream_verify_check.rs crates/mesh-specialize/KNOWLEDGE/findings/layer00-gdn-diagnostic-20261017.md "$base"/layer00_diagnostic/same_*.rs > "$out/owned-paths.txt"
test "$(wc -l < "$out/owned-paths.txt" | tr -d ' ')" = 10
while IFS= read -r path; do shasum -a 256 "$path"; done < "$out/owned-paths.txt" > "$out/owned-before.sha256"
git archive --format=tar HEAD > "$out/head.tar"
COPYFILE_DISABLE=1 tar -cf "$out/overlay.tar" -T "$out/owned-paths.txt"
while IFS= read -r path; do shasum -a 256 "$path"; done < "$out/owned-paths.txt" > "$out/owned-after-snapshot.sha256"
diff -u "$out/owned-before.sha256" "$out/owned-after-snapshot.sha256" > "$out/snapshot-stability.diff"
shasum -a 256 "$out/head.tar" "$out/overlay.tar" > "$out/archives.sha256"
