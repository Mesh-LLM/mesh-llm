#!/bin/bash
# Serial batch validation for the NInfer GDN gating + A8 split-shape ports.
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003
S=$R/target/specialize
cd $S
ORDER="gating gating2" bash $S/score-stream-20261006-gating.sh score-gating-20261006-a > /tmp/b-score.out 2>&1
bash $S/san-gating-20261006.sh gating-san-20261006 > /tmp/b-san.out 2>&1
ORDER="gsplit d2048" bash $S/chunk-bench-20261006-gating.sh gating-chunk-20261006 > /tmp/b-chunk.out 2>&1
PROMPTS="story-128 pg19-512" bash $S/prof-prefill-20261006-gating.sh gating-prof-20261006 > /tmp/b-prof.out 2>&1
date > /tmp/batch-gating.done
