#!/bin/bash
source /tmp/progress.sh 2>/dev/null
st=/tmp/p5run.steps; : > $st
bash /tmp/ptx.sh > /tmp/p5-ptx.out 2>&1; echo "ptx $?" >> $st
bash /tmp/tools.sh > /tmp/p5-tools.out 2>&1; echo "tools $?" >> $st
T=/tmp/p5a bash /tmp/t128.sh > /tmp/p5a.out 2>&1; echo "ab $?" >> $st
cd /home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003/target/specialize; REGEX=nvfp4_a4_linear_add_prefill_tma128 TOOLS="memcheck synccheck racecheck" bash /home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003/target/specialize/san-t128.sh p5-san-20261010 > /tmp/p5-san.out 2>&1; echo "san $?" >> $st
echo "ninfer $(systemctl --user is-active ninfer-qwen38)" >> $st
date > /tmp/p5run.done
