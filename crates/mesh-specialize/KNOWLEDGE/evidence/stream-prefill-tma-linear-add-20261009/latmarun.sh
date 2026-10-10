cd /home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003/target/specialize
REGEX=nvfp4_a4_linear_add_prefill_tma TOOLS="memcheck synccheck racecheck" bash /home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003/target/specialize/san-latma.sh latma-san-20261009 > /tmp/latma-san.out 2>&1; echo "san $?" >> /tmp/latmarun.steps
ORDER="d2048" bash /home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003/target/specialize/chunk-bench-tma.sh latma-def-chunk-20261009 > /tmp/latma-def.out 2>&1; echo "chunk $?" >> /tmp/latmarun.steps
systemctl --user is-active ninfer-qwen38 >> /tmp/latmarun.steps
date > /tmp/latmarun.done
