#!/bin/bash
# Native NInfer NVFP4 scale layout checks.
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003
S=$R/target/specialize
: > /tmp/nat.steps
ORDER="defaults" bash /tmp/bisect.sh > /tmp/nat-bisect.txt 2>&1; echo "bisect $?" >> /tmp/nat.steps
T=/tmp/nat-dec PT=nat-prof-20261010 bash /tmp/drun.sh > /tmp/nat-dec.out 2>&1; echo "drun $?" >> /tmp/nat.steps
T=/tmp/nat-pre bash /tmp/tma.sh > /tmp/nat-pre.out 2>&1; echo "pre $?" >> /tmp/nat.steps
cd $S && ORDER="d2048" bash $S/chunk-bench-tma.sh nat-chunk-20261010 > /tmp/nat-chunk.out 2>&1; echo "chunk $?" >> /tmp/nat.steps
ORDER="def" OUT=256 T=/tmp/nat-spec bash /tmp/spec.sh > /tmp/nat-spec.out 2>&1; echo "spec $?" >> /tmp/nat.steps
echo "ninfer $(systemctl --user is-active ninfer-qwen38)" >> /tmp/nat.steps
date > /tmp/nat.done
