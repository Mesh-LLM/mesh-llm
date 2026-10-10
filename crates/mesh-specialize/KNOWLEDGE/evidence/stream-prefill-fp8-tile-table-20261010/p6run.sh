#!/bin/bash
source /tmp/progress.sh
S=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003/target/specialize
rm -f /tmp/p6run.steps /tmp/p6run.done
step() { "$@"; echo "$STEP $?" >> /tmp/p6run.steps; }
STEP=ptx step bash /tmp/ptx.sh > /tmp/p6-ptx.out 2>&1
STEP=tools step bash /tmp/tools.sh > /tmp/p6-tools.out 2>&1
E=MESH_SPECIALIZE_FP8_PREFILL_TMA_TILE
STEP=ab step env T=/tmp/p6a PROMPTS="pg19-512 story-128" \
  ARMS="base t32=$E=t32r64 t64=$E=t64r256 base2 t96=$E=t96r256 t192=$E=t192r128" bash /tmp/arms.sh
echo "ninfer $(systemctl --user is-active ninfer-qwen38)" >> /tmp/p6run.steps
date > /tmp/p6run.done
