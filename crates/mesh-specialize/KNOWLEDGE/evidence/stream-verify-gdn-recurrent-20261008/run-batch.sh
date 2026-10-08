#!/bin/bash
# Serial batch validation for multi-row gdn_recurrent_ninfer (verify rows 2..=15).
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003
S=$R/target/specialize
cd $S
ORDER="defaults defspec1 defspec4" bash $S/perf-bench-20261003.sh rver-tm-20261008 > /tmp/r-tm.out 2>&1
ORDER="rver rver2" bash $S/score-stream-20261008-rver.sh score-rver-20261008-a > /tmp/r-score.out 2>&1
TOOLS="memcheck synccheck racecheck" bash $S/san-rver-20261008.sh rver-san-20261008 > /tmp/r-san.out 2>&1
date > /tmp/batch-rver.done
