#!/usr/bin/env bash
# Decode-mode stream scoring: control (combined exact stream stack) and candidates.
# Usage: ORDER="control portssplit" STREAMS=path bash score-stream-20261003.sh TRIAL
set -euo pipefail
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003
work=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927
artifact=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
xtask=$R/target/release/xtask
ptx=$R/target/specialize/probes.ptx
streams=${STREAMS:-$work/ppl-slice-streams.json}
trial=$R/target/specialize/$1
umask 077
mkdir "$trial"
cd "$trial"
sha256sum "$xtask" "$ptx" "$streams" "$0" > hashes-before.txt 2>/dev/null || true
nvidia-smi --query-gpu=index,uuid,name,driver_version,memory.used --format=csv > gpu.txt
for v in $(env | grep -o '^MESH_SPECIALIZE_[A-Z0-9_]*'); do unset "$v"; done
# shellcheck disable=SC1091
source "$work/gpu-exclusive.sh"
gpu_exclusive_begin
base="MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_AB_SCHEDULE=paired-fp64 MESH_SPECIALIZE_NVFP4_DECODE_SCHEDULE=prmt MESH_SPECIALIZE_ATTENTION_PROFILE=staged-fp64 MESH_SPECIALIZE_STAGED_FP64_SCHEDULE=prefix-parallel-v2 MESH_SPECIALIZE_SCORE_MODE=decode MESH_SPECIALIZE_SCORE_LOGITS_HASH=on"
declare -A cand
cand[control]="MESH_SPECIALIZE_FP8_DECODE_SCHEDULE=vector16 MESH_SPECIALIZE_FP8_QUANTIZE_SCHEDULE=reuse-input"
cand[portssplit]="MESH_SPECIALIZE_FP8_DECODE_SCHEDULE=a16 MESH_SPECIALIZE_GDN_DECODE_SCHEDULE=ninfer MESH_SPECIALIZE_ATTENTION_PROFILE=split-decode"
cand[portssplit2]="${cand[portssplit]}"
cand[native]="${cand[portssplit]} MESH_SPECIALIZE_FP8_PROFILE=native-prefill"
cand[native2]="${cand[native]}"
cand[ub]="${cand[native]} MESH_SPECIALIZE_FP8_RESIDUAL_SCHEDULE=fused MESH_SPECIALIZE_PROMPT_ATTENTION=ninfer"
cand[ub2]="${cand[ub]}"
cand[gdnc]="${cand[ub]} MESH_SPECIALIZE_GDN_PREFILL_SCHEDULE=chunked"
cand[gdnc2]="${cand[gdnc]}"
cand[verify]="${cand[gdnc]} MESH_SPECIALIZE_SCORE_MODE=verify"
cand[verify2]="${cand[verify]}"
cand[gdnn]="${cand[ub]} MESH_SPECIALIZE_GDN_PREFILL_SCHEDULE=ninfer"
cand[gdnn2]="${cand[gdnn]}"
cand[gating]="${cand[gdnn]}"
cand[gating2]="${cand[gdnn]}"
cand[swig]="${cand[gdnn]}"
cand[swig2]="${cand[gdnn]}"
cand[fsw]="${cand[gdnn]}"
cand[fsw2]="${cand[gdnn]}"
cand[rver]="${cand[gdnn]} MESH_SPECIALIZE_SCORE_MODE=verify"
cand[rver2]="${cand[rver]}"
for name in ${ORDER:-control portssplit portssplit2}; do
  status=0
  # shellcheck disable=SC2086
  env $base ${cand[$name]} systemd-run --user --scope --quiet --unit "score-$name-$(date +%s)" \
    -p MemoryMax=16G -p MemorySwapMax=0 timeout --kill-after=30s 7200 \
    "$xtask" specialize qwen-model-score --artifact "$artifact" --streams "$streams" \
    --context 512 --stride 256 --ptx "$ptx" --device 0 --output "$trial/$name" \
    > "$name.log" 2>&1 || status=$?
  echo "$name $status" >> exits.txt
done
sha256sum "$xtask" "$ptx" "$streams" > hashes-after.txt
date -Is > finished.txt
