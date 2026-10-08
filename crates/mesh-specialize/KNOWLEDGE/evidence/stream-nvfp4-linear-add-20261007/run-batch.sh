#!/bin/bash
# Serial batch validation for the NInfer NVFP4 A4 linear-add (down projection + residual) port.
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003
S=$R/target/specialize
cd $S
ORDER="defaults deflinadd" bash $S/perf-bench-20261003.sh linadd-tm-20261007 > /tmp/l-tm.out 2>&1
ORDER="linadd linadd2" bash $S/score-stream-20261007-linadd.sh score-linadd-20261007-a > /tmp/l-score.out 2>&1
ORDER="lasplit d2048" bash $S/chunk-bench-20261007-linadd.sh linadd-chunk-20261007 > /tmp/l-chunk.out 2>&1
PROMPTS="story-128 pg19-512" bash $S/prof-prefill-20261007-linadd.sh linadd-prof-20261007 > /tmp/l-prof.out 2>&1
TOOLS="memcheck synccheck racecheck" bash $S/san-linadd-20261007.sh linadd-san-20261007 > /tmp/l-san.out 2>&1
date > /tmp/batch-linadd.done
