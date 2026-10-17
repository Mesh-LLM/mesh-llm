#!/usr/bin/env bash
set -euo pipefail
out=$(dirname "$0")
export GIT_MASTER=1 GIT_OPTIONAL_LOCKS=0
git rev-parse HEAD > "$out/head.txt"
test "$(cat "$out/head.txt")" = cda6001d423d7928491233d75df4bdc3da500504
git status --short > "$out/status-before.txt"
git diff --binary HEAD > "$out/worktree.diff"
git diff --cached --binary > "$out/index.diff"
git ls-files -co --exclude-standard -z | sort -zu > "$out/source-paths.nul"
xargs -0 shasum -a 256 < "$out/source-paths.nul" > "$out/local-before.sha256"
COPYFILE_DISABLE=1 tar --null -T "$out/source-paths.nul" -czf "$out/source.tar.gz"
git archive --format=tar HEAD | gzip > "$out/head.tar.gz"
git ls-files --others --exclude-standard > "$out/untracked.txt"
while IFS= read -r path; do GIT_MASTER=1 git diff --no-index --binary /dev/null "$path" || test "$?" = 1; done < "$out/untracked.txt" > "$out/untracked.diff"
xargs -0 shasum -a 256 < "$out/source-paths.nul" > "$out/local-after-snapshot.sha256"
diff -u "$out/local-before.sha256" "$out/local-after-snapshot.sha256" > "$out/snapshot-stability.diff"
shasum -a 256 "$out"/*.tar.gz "$out"/*.diff "$out"/*.sh > "$out/snapshot.sha256"
