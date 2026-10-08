#!/bin/bash
# Serial batch validation for the NInfer FP8 A8 SwiGLU port.
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003
S=$R/target/specialize
cd $S
ORDER="defaults deffsw" bash $S/perf-bench-20261003.sh fsw-tm-20261008 > /tmp/f-tm.out 2>&1
ORDER="fsw fsw2" bash $S/score-stream-20261008-fsw.sh score-fsw-20261008-a > /tmp/f-score.out 2>&1
ORDER="fswsplit d2048" bash $S/chunk-bench-20261008-fsw.sh fsw-chunk-20261008 > /tmp/f-chunk.out 2>&1
PROMPTS="story-128 pg19-512" bash $S/prof-prefill-20261008-fsw.sh fsw-prof-20261008 > /tmp/f-prof.out 2>&1
TOOLS="memcheck synccheck racecheck" bash $S/san-fsw-20261008.sh fsw-san-20261008 > /tmp/f-san.out 2>&1
date > /tmp/batch-fsw.done
