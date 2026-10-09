cd /home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003/target/specialize
REGEX="embedding_norm_bf16" TOOLS="synccheck memcheck" bash /home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003/target/specialize/san-batchb.sh batchb-san2-20261009 > /tmp/d4fix-san.out 2>&1
T=/tmp/d4fix PT=d4fix-prof-20261009 bash /tmp/drun.sh > /tmp/d4fix.out 2>&1
date > /tmp/d4fix.done
