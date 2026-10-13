set -u
T=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003/target/specialize/w61-8kreg-20261012; mkdir -p $T
ORDER="def= r5=MESH_SPECIALIZE_MTP_DRAFT_PREFILL_ROWS=5 def2= r52=MESH_SPECIALIZE_MTP_DRAFT_PREFILL_ROWS=5" OUT=256 PROMPTS="pg19-8k" T=$T/mtp4 bash /tmp/spec.sh > $T/mtp4.log 2>&1; echo "mtp4 $?" >> $T/steps
systemctl --user is-active ninfer-qwen38 > $T/service.txt; touch $T/done
