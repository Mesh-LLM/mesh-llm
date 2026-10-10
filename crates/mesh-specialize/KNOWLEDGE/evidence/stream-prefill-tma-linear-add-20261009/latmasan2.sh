while [ ! -e /tmp/latmarun.done ]; do sleep 30; done
cd /home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003/target/specialize
REGEX=nvfp4_a4_linear_add_prefill_tma TOOLS="memcheck synccheck racecheck" bash /home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003/target/specialize/san-latma2.sh latma-san2-20261009 > /tmp/latma-san2.out 2>&1
echo "san2 $?" > /tmp/latmasan2.done
