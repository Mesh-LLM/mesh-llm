#!/bin/bash
S=/tmp/p8crun.steps; : > $S; rm -f /tmp/p8crun.done
bash /tmp/tools.sh > /tmp/p8c-tools.out 2>&1; echo "tools $?" >> $S
T=/tmp/p8c PROMPTS='pg19-512 story-128' ARMS='off on=MESH_SPECIALIZE_FUSED_NORM_FP8=on off2 on2=MESH_SPECIALIZE_FUSED_NORM_FP8=on' bash /tmp/arms.sh > /tmp/p8c-ab.out 2>&1; echo "ab $?" >> $S
echo "ninfer $(systemctl --user is-active ninfer-qwen38)" >> $S
date > /tmp/p8crun.done
