#!/usr/bin/env bash
set -euo pipefail
out=$(dirname "$0")
exec > "$out/snapshot.log" 2>&1
trap 'printf "%s\n" "$?" > "$out/snapshot.exit"' EXIT
export GIT_MASTER=1 GIT_OPTIONAL_LOCKS=0
git rev-parse HEAD > "$out/head.txt"
test "$(cat "$out/head.txt")" = 3864c75e14c68e81e6d2320d43638d71eea3948f
git status --short > "$out/status-before.txt"
git diff --binary HEAD > "$out/worktree.diff"
git diff --cached --binary > "$out/index.diff"
test ! -s "$out/index.diff"
git ls-files -co --exclude-standard -z | sort -zu > "$out/paths.nul"
git ls-files -mo --exclude-standard | sort -u > "$out/owned-paths.txt"
test "$(wc -l < "$out/owned-paths.txt" | tr -d ' ')" = 9
xargs -0 shasum -a 256 < "$out/paths.nul" > "$out/source-before.sha256"
while IFS= read -r path; do shasum -a 256 "$path"; done < "$out/owned-paths.txt" > "$out/owned.sha256"
COPYFILE_DISABLE=1 tar --null -T "$out/paths.nul" -cf "$out/source.tar"
git archive --format=tar HEAD > "$out/head.tar"
git ls-files --others --exclude-standard > "$out/untracked.txt"
cp "$out/worktree.diff" "$out/full-input-delta.diff"
while IFS= read -r path; do git diff --no-index --binary /dev/null "$path" || test "$?" = 1; done < "$out/untracked.txt" >> "$out/full-input-delta.diff"
xargs -0 shasum -a 256 < "$out/paths.nul" > "$out/source-after-export.sha256"
diff -u "$out/source-before.sha256" "$out/source-after-export.sha256" > "$out/snapshot-stability.diff"
shasum -a 256 "$out"/*.tar "$out"/*.diff "$out"/*.txt "$out"/*.sh "$out/source-before.sha256" "$out/owned.sha256" > "$out/archives.sha256"
