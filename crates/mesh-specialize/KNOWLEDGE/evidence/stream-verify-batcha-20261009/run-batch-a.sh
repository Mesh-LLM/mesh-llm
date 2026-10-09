#!/usr/bin/env bash
# Batch A sweep (verify path): V1 batched head (default), V2 small-T GDN gating, V3 fine verify attention.
set -u
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003
S=$R/target/specialize
cd "$S" || exit 2
A="MESH_SPECIALIZE_GDN_GATING_SCHEDULE=ninfer MESH_SPECIALIZE_VERIFY_ATTENTION_SCHEDULE=fine"
OLD="MESH_SPECIALIZE_HEAD_SCHEDULE=mma"
SP="MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_SPECULATION"
# candidates for perf-bench (names must start with def)
cp perf-bench-20261003.sh perf-bench-batcha.sh
sed -i "/^order=(/i cand[defolda]=\"$OLD\"\ncand[defbata]=\"$A\"\ncand[defspec1a]=\"$SP=mtp1 $A\"\ncand[defspec4a]=\"$SP=mtp4 $A\"\ncand[defspec4old]=\"$SP=mtp4 $OLD\"" perf-bench-batcha.sh
ORDER="defolda defbata" bash perf-bench-batcha.sh batcha-tok-20261009 > /tmp/ba-tok.out 2>&1
echo "tok $?" >> /tmp/ba-steps.txt
ORDER="defspec4old defspec4a defspec1a" bash perf-bench-batcha.sh batcha-spec-20261009 > /tmp/ba-spec.out 2>&1
echo "spec $?" >> /tmp/ba-steps.txt
ORDER="d2048" bash chunk-bench-20261008-fsw.sh batcha-chunk-20261009 > /tmp/ba-chunk.out 2>&1
echo "chunk $?" >> /tmp/ba-steps.txt
# verify-mode quality score: current defaults + Batch A env, two repeats
cp score-stream-20261008-fsw.sh score-batcha.sh
sed -i "s|^base=.*|base=\"MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_SCORE_LOGITS_HASH=on\"|" score-batcha.sh
sed -i "/^for name in/i cand[verold]=\"MESH_SPECIALIZE_SCORE_MODE=verify $OLD\"\ncand[vera]=\"MESH_SPECIALIZE_SCORE_MODE=verify $A\"\ncand[vera2]=\"\${cand[vera]}\"" score-batcha.sh
ORDER="vera vera2 verold" bash score-batcha.sh score-batcha-20261009 > /tmp/ba-score.out 2>&1
echo "score $?" >> /tmp/ba-steps.txt
# sanitizers on new kernels, spec mtp4 eager
cp san-fsw-20261008.sh san-batcha.sh
sed -i "s|^source \"\$work/gpu-exclusive.sh\"|export MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_SPECULATION=mtp4 MESH_SPECIALIZE_DECODE_GRAPH=off MESH_SPECIALIZE_VERIFY_GRAPH=off $A\nsource \"\$work/gpu-exclusive.sh\"|" san-batcha.sh
sed -i "s|--output-tokens 4 |--output-tokens 12 |" san-batcha.sh
REGEX="fp8_a16_head_mma_rows|gdn_gating_small_t_partial|gdn_gating_ninfer_finish|attention_split_fine_bf16" \
  TOOLS="memcheck synccheck racecheck" bash san-batcha.sh batcha-san-20261009 > /tmp/ba-san.out 2>&1
echo "san $?" >> /tmp/ba-steps.txt
EXTRA="$A" bash /tmp/prof-verify2.sh batcha-prof-20261009 > /tmp/ba-prof.out 2>&1
echo "prof $?" >> /tmp/ba-steps.txt
systemctl --user is-active ninfer-qwen38 >> /tmp/ba-steps.txt 2>&1
date -Is > /tmp/batch-a.done
