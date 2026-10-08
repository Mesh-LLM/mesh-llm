#!/bin/bash
# Serial batch validation for the NInfer-shaped NVFP4 activation quantize port (expected bit-identical).
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003
S=$R/target/specialize
cd $S
ORDER="defaults defqwarp" bash $S/perf-bench-20261003.sh quant-tm-20261008 > /tmp/q-tm.out 2>&1
ORDER="qwarp d2048" bash $S/chunk-bench-20261008-quant.sh quant-chunk-20261008 > /tmp/q-chunk.out 2>&1
PROMPTS="story-128 pg19-512" bash $S/prof-prefill-20261008-quant.sh quant-prof-20261008 > /tmp/q-prof.out 2>&1
TOOLS="memcheck synccheck racecheck" bash $S/san-quant-20261008.sh quant-san-20261008 > /tmp/q-san.out 2>&1
date > /tmp/batch-quant.done
