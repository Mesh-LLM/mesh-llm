#!/bin/bash
S=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003/target/specialize
T=/tmp/p3a PT=p3a-prof-20261010 bash /tmp/drun.sh > /tmp/p3a.out 2>&1
echo "drun $?" >> /tmp/p3run.steps
cd $S; ORDER="d2048" bash $S/chunk-bench-tma.sh p3a-chunk-20261010 > /tmp/p3a-chunk.out 2>&1
echo "chunk $?" >> /tmp/p3run.steps
cd $S; bash $S/prof-prefill-tma.sh p3a-pprof-20261010 > /tmp/p3a-pprof.out 2>&1
echo "pprof $?" >> /tmp/p3run.steps
systemctl --user is-active ninfer-qwen38 >> /tmp/p3run.steps
date > /tmp/p3run.done
