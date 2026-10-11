S=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003/target/specialize
T=$S/w3-combo-20261011; mkdir -p $T
ARMS="base= combo=MESH_SPECIALIZE_NVFP4_TMA_LDM=on,MESH_SPECIALIZE_FP8_MMA=mxf8f6f4" PROMPTS="pg19-512 story-128" T=$T/prefill bash /tmp/arms.sh > $T/prefill.log 2>&1
ORDER="d2048 combo" bash $S/chunk-bench-w2.sh w3-chunk-20261011 > $T/chunk.log 2>&1
systemctl --user is-active ninfer-qwen38 > $T/service.txt; touch $T/done
