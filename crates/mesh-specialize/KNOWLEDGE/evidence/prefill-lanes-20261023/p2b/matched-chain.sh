#!/usr/bin/env bash
set -uo pipefail
R=/home/ndizazzo/dev/mesh/worktrees/prefill-p2b-20261023
exec >>"$R/matched-chain.console.log" 2>&1
printf 'M2 waiting %s\n' "$(date --iso-8601=seconds)"
while kill -0 797033 2>/dev/null || kill -0 646008 2>/dev/null; do sleep 30; done
printf 'M2 chains-done %s\n' "$(date --iso-8601=seconds)"
bash "$R/p2b-profile.sh"
MR="$R/src/crates/mesh-specialize/KNOWLEDGE/evidence/matched-runner-20261017"
rc=0
R="$R/src" OURS_XTASK="$R/bundle/xtask" PTX="$R/bundle/probes.ptx" NINFER_XTASK="$R/bundle/xtask" \
  EXPECTED_NINFER_HEAD=64d10fbf9f8e6bfc79ab0570b94674c5b9997929 REPS=7 FP8_KV_OURS=on \
  CONFIGS="fastest" INPUTS="pg19-8k:8192 wiki-32k:32767" OURS_FASTEST_ENV="MESH_SPECIALIZE_SPECULATION=mtp4 MESH_SPECIALIZE_MTP_SESSION_REUSE=on MESH_SPECIALIZE_VERIFY_DOWN_ADD=on MESH_SPECIALIZE_VERIFY_FP8_SWIGLU=on MESH_SPECIALIZE_KV_DTYPE=fp8 MESH_SPECIALIZE_KV_FP8_VERIFY_MMA=on MESH_SPECIALIZE_KV_FP8_GROUPED=on MESH_SPECIALIZE_KV_FP8_PROMPT_MMA=on MESH_SPECIALIZE_SESSION_ZERO=device MESH_SPECIALIZE_KV_FP8_PROMPT_MMA_V2=on MESH_SPECIALIZE_PREFILL_SMALL_KERNELS=on MESH_SPECIALIZE_FP8_SWIGLU_TMA=bulk" OURS_FASTEST_LONG_ENV="MESH_SPECIALIZE_SPECULATION=mtp4 MESH_SPECIALIZE_MTP_SESSION_REUSE=on MESH_SPECIALIZE_VERIFY_DOWN_ADD=on MESH_SPECIALIZE_VERIFY_FP8_SWIGLU=on MESH_SPECIALIZE_KV_DTYPE=fp8 MESH_SPECIALIZE_KV_FP8_VERIFY_MMA=on MESH_SPECIALIZE_KV_FP8_GROUPED=on MESH_SPECIALIZE_KV_FP8_PROMPT_MMA=on MESH_SPECIALIZE_SESSION_ZERO=device MESH_SPECIALIZE_KV_FP8_PROMPT_MMA_V2=on MESH_SPECIALIZE_PREFILL_SMALL_KERNELS=on MESH_SPECIALIZE_FP8_SWIGLU_TMA=bulk" \
  bash "$MR/run-matched.sh" "/home/ndizazzo/dev/mesh/worktrees/prefill-p2b-20261023/matched" > "/home/ndizazzo/dev/mesh/worktrees/prefill-p2b-20261023/matched.console.log" 2>&1 || rc=$?
printf 'M2 matched rc=%s\n' "$rc"
printf 'M2_EXIT %s\n' "$(date --iso-8601=seconds)"
