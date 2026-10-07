#!/bin/bash
# Serial batch validation for the NInfer prefill conv and gated RMS norm ports.
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003
S=$R/target/specialize
cd $S
ORDER="defaults defconv" bash $S/perf-bench-20261003.sh conv-tm-20261006 > /tmp/c-tm.out 2>&1
ORDER="conv conv2" bash $S/score-stream-20261006-conv.sh score-conv-20261006-a > /tmp/c-score.out 2>&1
ORDER="convsplit d2048" bash $S/chunk-bench-20261006-conv.sh conv-chunk-20261006 > /tmp/c-chunk.out 2>&1
PROMPTS="story-128 pg19-512" bash $S/prof-prefill-20261006-conv.sh conv-prof-20261006 > /tmp/c-prof.out 2>&1
TOOLS="memcheck synccheck racecheck" bash $S/san-conv-20261006.sh conv-san-20261006 > /tmp/c-san.out 2>&1
date > /tmp/batch-conv.done
