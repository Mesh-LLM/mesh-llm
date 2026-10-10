#!/usr/bin/env bash
# Sanitizers for NVFP4 kernels after the native M128x4 weight-scale layout change.
S=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003/target/specialize
source /tmp/progress.sh
cd "$S"
# Spec path (story-128 prefill t128 kernels, decode, verify small-T); racecheck limited to 4 launches per kernel.
sed 's/--racecheck-memcpy-async no/--racecheck-memcpy-async no --launch-count 4/' san-batcha.sh > san-nat-spec.sh
R1="nvfp4_a4_swiglu_prefill|nvfp4_a4_linear_add_prefill|nvfp4_a4_prefill|nvfp4_swiglu_a16|nvfp4_decode|nvfp4_a16_small_t|nvfp4_swiglu_small_t|nvfp4_linear"
prog "start spec sanitizers"
REGEX="$R1" TOOLS="memcheck synccheck racecheck" bash san-nat-spec.sh nat-san-spec-20261010 > /tmp/natsan-spec.out 2>&1
echo "spec $?" >> /tmp/natsan.steps
prog "done spec sanitizers"
# 2048-row chunk path (TMA SwiGLU + linear+add); san-fp8tma.sh already limits racecheck to 4 launches.
prog "start tma sanitizers"
REGEX="nvfp4_a4_swiglu_prefill_tma|nvfp4_a4_linear_add_prefill_tma" TOOLS="memcheck synccheck racecheck" bash san-fp8tma.sh nat-san-tma-20261010 > /tmp/natsan-tma.out 2>&1
echo "tma $?" >> /tmp/natsan.steps
prog "done tma sanitizers"
echo "ninfer $(systemctl --user is-active ninfer-qwen38)" >> /tmp/natsan.steps
date > /tmp/natsan.done
