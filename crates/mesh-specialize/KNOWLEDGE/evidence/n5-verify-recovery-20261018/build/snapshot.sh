#!/usr/bin/env bash
set -euo pipefail
out=$(dirname "$(realpath "$0")")
export GIT_OPTIONAL_LOCKS=0
GIT_MASTER=1 git rev-parse HEAD > "$out/HEAD"
test "$(< "$out/HEAD")" = b8a58f629ed6a321edcbe53f572927c8747ba3ce
GIT_MASTER=1 git diff --cached --exit-code
GIT_MASTER=1 git branch --show-current > "$out/branch.txt"
index=$(GIT_MASTER=1 git rev-parse --git-path index)
shasum -a 256 "$index" > "$out/index-before.sha256"
GIT_MASTER=1 git status --porcelain=v1 --untracked-files=all > "$out/status-before.txt"
GIT_MASTER=1 git diff --binary HEAD > "$out/tracked.diff"
GIT_MASTER=1 git ls-files -z --cached --others --exclude-standard > "$out/paths.nul"
GIT_MASTER=1 git ls-files -z --modified --others --exclude-standard > "$out/owned-paths.nul"
tr '\0' '\n' < "$out/owned-paths.nul" > "$out/owned-paths.txt"
test "$(wc -l < "$out/owned-paths.txt" | tr -d ' ')" = 28
test "$(rg -c '^\?\?' "$out/status-before.txt")" = 7
xargs -0 shasum -a 256 < "$out/paths.nul" > "$out/source-before.sha256"
xargs -0 shasum -a 256 < "$out/owned-paths.nul" > "$out/owned-before.sha256"
GIT_MASTER=1 git archive --format=tar HEAD | gzip > "$out/baseline.tar.gz"
COPYFILE_DISABLE=1 tar -czf "$out/candidate.tar.gz" --null -T "$out/paths.nul"
shasum -a 256 "$out/"*.tar.gz "$out/tracked.diff" "$out/source-before.sha256" "$out/owned-before.sha256" > "$out/inputs.sha256"
xargs -0 shasum -a 256 < "$out/paths.nul" > "$out/source-snapshot-after.sha256"
cmp "$out/source-before.sha256" "$out/source-snapshot-after.sha256"
shasum -a 256 "$index" > "$out/index-snapshot-after.sha256"
cmp "$out/index-before.sha256" "$out/index-snapshot-after.sha256"
