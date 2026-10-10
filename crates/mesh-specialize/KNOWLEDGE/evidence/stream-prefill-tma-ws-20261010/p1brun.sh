#!/bin/bash
rm -f /tmp/p1brun.steps /tmp/p1brun.done
bash /tmp/tools.sh > /tmp/p1b-tools.out 2>&1; echo "tools $?" >> /tmp/p1brun.steps
T=/tmp/p1b PROMPTS="pg19-512" ARMS="off ws=MESH_SPECIALIZE_NVFP4_TMA_WS=on off2 ws2=MESH_SPECIALIZE_NVFP4_TMA_WS=on" bash /tmp/arms.sh > /tmp/p1b-ab.out 2>&1; echo "ab $?" >> /tmp/p1brun.steps
echo "ninfer $(systemctl --user is-active ninfer-qwen38)" >> /tmp/p1brun.steps
date > /tmp/p1brun.done
