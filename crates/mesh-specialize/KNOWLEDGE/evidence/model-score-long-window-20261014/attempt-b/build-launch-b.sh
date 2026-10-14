#!/usr/bin/env bash
set -uo pipefail
bash /home/ndizazzo/dev/mesh/worktrees/item23-score-b-20261014.8CfYnT/build-b.sh > /home/ndizazzo/dev/mesh/worktrees/item23-score-b-20261014.8CfYnT/build.console.log 2>&1
rc=$?
if ((rc == 0)); then bash /home/ndizazzo/dev/mesh/worktrees/item23-score-b-20261014.8CfYnT/tests-b.sh > /home/ndizazzo/dev/mesh/worktrees/item23-score-b-20261014.8CfYnT/tests.console.log 2>&1; rc=$?; fi
printf 'EXIT=%s\n' "$rc"
tmux wait-for -S item23-build-b-done
exit "$rc"
