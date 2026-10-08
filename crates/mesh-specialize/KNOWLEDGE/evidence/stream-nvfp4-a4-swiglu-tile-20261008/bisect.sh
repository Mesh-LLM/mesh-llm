#!/bin/bash
# Short bisect: which env combination produces finite logits.
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003
work=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927
T=$R/target/specialize/bisect-$(date +%H%M%S)
mkdir -p $T; cd $T
for v in $(env | grep -o '^MESH_SPECIALIZE_[A-Z0-9_]*'); do unset $v; done
source $work/gpu-exclusive.sh; gpu_exclusive_begin
declare -A c
c[native_split]="MESH_SPECIALIZE_FP8_PREFILL_SCHEDULE=native MESH_SPECIALIZE_GDN_GATING_SCHEDULE=split"
c[native_gating]="MESH_SPECIALIZE_FP8_PREFILL_SCHEDULE=native"
c[a8_split]="MESH_SPECIALIZE_GDN_GATING_SCHEDULE=split"
c[defaults]=""
c[swsplit]="MESH_SPECIALIZE_NVFP4_SWIGLU_PREFILL_SCHEDULE=split"
c[convsplit]="MESH_SPECIALIZE_GDN_CONV_PREFILL_SCHEDULE=split MESH_SPECIALIZE_GDN_NORM_PREFILL_SCHEDULE=split"
c[lasplit]="MESH_SPECIALIZE_NVFP4_LINEAR_ADD_PREFILL_SCHEDULE=split"
c[qwarp]="MESH_SPECIALIZE_NVFP4_QUANTIZE_SCHEDULE=warp"
c[t256]="MESH_SPECIALIZE_NVFP4_A4_TILE=t256"
c[t128]="MESH_SPECIALIZE_NVFP4_A4_TILE=t128"
c[fswsplit]="MESH_SPECIALIZE_FP8_SWIGLU_PREFILL_SCHEDULE=split"
for n in ${ORDER:-native_split native_gating a8_split}; do
  env ${c[$n]} systemd-run --user --scope --quiet -p MemoryMax=32G timeout 900 \
    $R/target/release/xtask specialize qwen-model-bench --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
    --tokens "$(cat $work/tokens-story-128.txt)" --output-tokens 8 --repetitions 1 \
    --ptx $R/target/specialize/probes.ptx --device 0 --output $T/$n.json > $T/$n.log 2>&1
  echo "$n $? $(jq -c '[.error, (.repetitions[0].generated_token_ids // [])[0:8]]' $T/$n.json)"
done
