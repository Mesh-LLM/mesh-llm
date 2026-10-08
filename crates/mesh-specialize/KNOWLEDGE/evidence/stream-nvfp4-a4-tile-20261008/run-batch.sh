#!/bin/bash
# Serial batch validation for the 128-token NVFP4 A4 prefill tiles (expected bit-identical).
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003
S=$R/target/specialize
cd $S
ORDER="defaults deft256" bash $S/perf-bench-20261003.sh tile-tm-20261008 > /tmp/t-tm.out 2>&1
ORDER="t128 d2048" bash $S/chunk-bench-20261008-tile.sh tile-chunk-20261008 > /tmp/t-chunk.out 2>&1
PROMPTS="story-128 pg19-512" bash $S/prof-prefill-20261008-tile.sh tile-prof-20261008 > /tmp/t-prof.out 2>&1
TOOLS="memcheck synccheck racecheck" bash $S/san-tile-20261008.sh tile-san-20261008 > /tmp/t-san.out 2>&1
date > /tmp/batch-tile.done
