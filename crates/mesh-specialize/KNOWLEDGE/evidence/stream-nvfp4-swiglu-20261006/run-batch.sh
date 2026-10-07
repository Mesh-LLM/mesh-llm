#!/bin/bash
# Serial batch validation for the NInfer NVFP4 A4 SwiGLU prefill port.
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003
S=$R/target/specialize
cd $S
ORDER="swig swig2" bash $S/score-stream-20261006-swig.sh score-swig-20261006-a > /tmp/s-score.out 2>&1
ORDER="swsplit d2048" bash $S/chunk-bench-20261006-swig.sh swig-chunk-20261006 > /tmp/s-chunk.out 2>&1
PROMPTS="story-128 pg19-512" bash $S/prof-prefill-20261006-swig.sh swig-prof-20261006 > /tmp/s-prof.out 2>&1
TOOLS="memcheck synccheck racecheck" bash $S/san-swig-20261006.sh swig-san-20261006 > /tmp/s-san.out 2>&1
date > /tmp/batch-swig.done
