#!/bin/bash
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003; S=$R/target/specialize
ST=/tmp/p1run.steps; rm -f $ST /tmp/p1run.done
cd $R/crates/mesh-specialize && touch src/kernels/cuda/stream_forward/nvfp4_swiglu_tma.rs src/kernels/cuda/stream_forward/nvfp4_swiglu_prefill.rs src/kernels/cuda/stream_forward/nvfp4_linear_add_prefill.rs
bash /tmp/tools.sh > /tmp/p1-tools.out 2>&1; echo "tools $?" >> $ST
T=/tmp/p1a PROMPTS="pg19-512" ARMS="off ws=MESH_SPECIALIZE_NVFP4_TMA_WS=on off2 ws2=MESH_SPECIALIZE_NVFP4_TMA_WS=on" bash /tmp/arms.sh > /tmp/p1a.out 2>&1; echo "ab $?" >> $ST
grep -q 'env_of\[ws\]' $S/chunk-bench-tma.sh || sed -i '/^env_of\[d2048\]/a env_of[ws]="MESH_SPECIALIZE_NVFP4_TMA_WS=on"; chunk_of[ws]=2048' $S/chunk-bench-tma.sh
cd $S && ORDER="d2048 ws" bash $S/chunk-bench-tma.sh p1-chunk-20261010 > /tmp/p1-chunk.out 2>&1; echo "chunk $?" >> $ST
echo "ninfer $(systemctl --user is-active ninfer-qwen38)" >> $ST
date > /tmp/p1run.done
