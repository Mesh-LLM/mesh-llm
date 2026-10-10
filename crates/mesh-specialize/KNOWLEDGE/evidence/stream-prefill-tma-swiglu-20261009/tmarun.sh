#!/bin/bash
# TMA SwiGLU prefill: chunked bench, prefill profile, sanitizers.
S=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003/target/specialize
cd $S
sed 's/^env_of\[d2048\]=""; chunk_of\[d2048\]=2048$/&\nenv_of[tma]="MESH_SPECIALIZE_NVFP4_SWIGLU_TMA_SCHEDULE=tma"; chunk_of[tma]=2048/' \
  chunk-bench-20261008-fsw.sh > chunk-bench-tma.sh
sed 's/^for v in .*unset.*done$/&\n[ -n "${EXTRA:-}" ] \&\& export $EXTRA/' prof-prefill-20261008-fsw.sh > prof-prefill-tma.sh
sed 's/^export MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_DECODE_GRAPH=off$/export MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_DECODE_GRAPH=off MESH_SPECIALIZE_NVFP4_SWIGLU_TMA_SCHEDULE=tma/' \
  san-batchb.sh | sed 's/tokens-story-128.txt/tokens-pg19-512.txt/g' > san-tma.sh
grep -c 'env_of\[tma\]' chunk-bench-tma.sh > /tmp/tmarun.check
grep -c 'EXTRA' prof-prefill-tma.sh >> /tmp/tmarun.check
grep -c 'TMA_SCHEDULE=tma' san-tma.sh >> /tmp/tmarun.check
ORDER="d2048 tma" bash chunk-bench-tma.sh tma-chunk-20261009 > /tmp/tmarun-chunk.out 2>&1; echo "chunk $?" >> /tmp/tmarun.steps
PROMPTS="pg19-512 wiki-2k" EXTRA="MESH_SPECIALIZE_NVFP4_SWIGLU_TMA_SCHEDULE=tma" bash prof-prefill-tma.sh tma-prof-20261009 > /tmp/tmarun-prof.out 2>&1; echo "prof $?" >> /tmp/tmarun.steps
PROMPTS="pg19-512 wiki-2k" bash prof-prefill-tma.sh cp-prof-20261009 > /tmp/tmarun-prof2.out 2>&1; echo "prof2 $?" >> /tmp/tmarun.steps
REGEX="nvfp4_a4_swiglu_prefill_tma" TOOLS="memcheck synccheck racecheck" bash san-tma.sh tma-san-20261009 > /tmp/tmarun-san.out 2>&1; echo "san $?" >> /tmp/tmarun.steps
date > /tmp/tmarun.done
