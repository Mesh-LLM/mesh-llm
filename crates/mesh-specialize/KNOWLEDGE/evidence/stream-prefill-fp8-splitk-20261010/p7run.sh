#!/bin/bash
rm -f /tmp/p7run.steps /tmp/p7run.done
bash /tmp/tools.sh > /tmp/p7-tools.out 2>&1; echo "tools $?" >> /tmp/p7run.steps
T=/tmp/p7a PROMPTS='pg19-512 story-128' ARMS='off s2=MESH_SPECIALIZE_FP8_PREFILL_SPLITK=2 s4=MESH_SPECIALIZE_FP8_PREFILL_SPLITK=4 off2' bash /tmp/arms.sh > /tmp/p7a.out 2>&1; echo "ab $?" >> /tmp/p7run.steps
echo "ninfer $(systemctl --user is-active ninfer-qwen38)" >> /tmp/p7run.steps
date > /tmp/p7run.done
