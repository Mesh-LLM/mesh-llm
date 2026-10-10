#!/bin/bash
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003; S=$R/target/specialize; cd $S
grep -q 'env_of\[fp8tma\]' chunk-bench-tma.sh || sed -i '29a env_of[fp8tma]="MESH_SPECIALIZE_FP8_PREFILL_TMA_SCHEDULE=tma"; chunk_of[fp8tma]=2048' chunk-bench-tma.sh
ORDER="d2048 fp8tma" bash $S/chunk-bench-tma.sh fp8tma-chunk-20261009 > /tmp/fp8-chunk.out 2>&1; echo "chunk $?" >> /tmp/fp8run.steps
sed 's/MESH_SPECIALIZE_NVFP4_LINEAR_ADD_TMA_SCHEDULE=tma/MESH_SPECIALIZE_FP8_PREFILL_TMA_SCHEDULE=tma/' san-latma3.sh > san-fp8tma.sh
REGEX=fp8_a8_prefill_tma TOOLS="memcheck synccheck racecheck" LAUNCHES=4 bash $S/san-fp8tma.sh fp8tma-san-20261009 > /tmp/fp8-san.out 2>&1; echo "san $?" >> /tmp/fp8run.steps
systemctl --user is-active ninfer-qwen38 >> /tmp/fp8run.steps
date > /tmp/fp8run.done
