#!/usr/bin/env bash
# Combined sweep at HEAD: chunk 2K/8K, then same-day NInfer reference run.
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003
S=$R/target/specialize
source /tmp/progress.sh 2>/dev/null || prog() { :; }
steps=/tmp/sweep.steps
: > "$steps"
step() { local n=$1; shift; prog "start $n"; "$@" > "/tmp/sweep-$n.out" 2>&1; local rc=$?; echo "$n $rc" >> "$steps"; prog "done $n exit=$rc"; }
step chunk env ORDER=d2048 bash "$S/chunk-bench-tma.sh" sweep-chunk-20261010
step ninfer bash /tmp/run-ninfer-rebase.sh "$S/sweep-ninfer-20261010"
echo "ninfer $(systemctl --user is-active ninfer-qwen38)" >> "$steps"
date > /tmp/sweep.done
