#!/bin/bash
source /tmp/progress.sh
rm -f /tmp/p8run.steps /tmp/p8run.done
step() { "$@"; echo "$STEP $?" >> /tmp/p8run.steps; }
STEP=tools step bash /tmp/tools.sh > /tmp/p8-tools.out 2>&1
E=MESH_SPECIALIZE_FUSED_NORM_FP8
STEP=ab step env T=/tmp/p8a PROMPTS="pg19-512 story-128" ARMS="off on=$E=on off2 on2=$E=on" bash /tmp/arms.sh
echo "ninfer $(systemctl --user is-active ninfer-qwen38)" >> /tmp/p8run.steps
date > /tmp/p8run.done
