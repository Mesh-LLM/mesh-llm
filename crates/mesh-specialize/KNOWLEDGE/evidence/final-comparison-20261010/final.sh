#!/bin/bash
# Final whole-model measurement with current defaults (2026-10-10).
set -u
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003
S=$R/target/specialize
T=${T:-/tmp/final}
mkdir -p $T
: > $T/steps.txt
bash /tmp/tools.sh > $T/tools.log 2>&1; echo "tools $?" >> $T/steps.txt
T=$T/spec ORDER="defaults" PROMPTS="pg19-512 story-128" SPEC=mtp4 OUT=256 bash /tmp/spec.sh > $T/spec.out 2>&1; echo "spec $?" >> $T/steps.txt
T=$T/dec PT=final-prof-20261010 bash /tmp/drun.sh > $T/dec.out 2>&1; echo "dec $?" >> $T/steps.txt
cd $S && ORDER="d2048" bash $S/chunk-bench-tma.sh final-chunk-20261010 > $T/chunk.out 2>&1; echo "chunk $?" >> $T/steps.txt
systemctl --user is-active ninfer-qwen38 >> $T/steps.txt
date > $T/finished.txt
