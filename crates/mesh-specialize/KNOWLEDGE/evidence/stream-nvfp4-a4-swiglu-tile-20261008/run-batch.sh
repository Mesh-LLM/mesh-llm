#!/bin/bash
# Serial batch validation for the 128-token NVFP4 A4 SwiGLU tile (expected bit-identical).
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003
S=$R/target/specialize
cd $S
ORDER="defaults deft256" bash $S/perf-bench-20261003.sh swt-tm-20261008 > /tmp/w-tm.out 2>&1
PROMPTS="story-128 pg19-512" bash $S/prof-prefill-20261008-swt.sh swt-prof-20261008 > /tmp/w-prof.out 2>&1
TOOLS="memcheck synccheck racecheck" bash $S/san-swt-20261008.sh swt-san-20261008 > /tmp/w-san.out 2>&1
date > /tmp/batch-swt.done
