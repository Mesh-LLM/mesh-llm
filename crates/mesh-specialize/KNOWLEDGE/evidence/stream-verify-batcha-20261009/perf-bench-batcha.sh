#!/usr/bin/env bash
# Paired decode bench: combined control vs new opt-in decode paths.
set -uo pipefail
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003
work=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927
trial="$R/target/specialize/$1"
artifact=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
xtask="$R/target/release/xtask"
ptx="$R/target/specialize/probes.ptx"
umask 077
mkdir "$trial" || exit 2
cd "$trial" || exit 2
sha256sum "$xtask" "$ptx" "$work/tokens-story-128.txt" "$work/tokens-pg19-512.txt" "$0" > hashes-before.txt
nvidia-smi --query-gpu=uuid,name,driver_version,clocks.sm,clocks.mem --format=csv > gpu.txt
for v in $(env | grep -o '^MESH_SPECIALIZE_[A-Z0-9_]*'); do unset "$v"; done
source "$work/gpu-exclusive.sh"
gpu_exclusive_begin

base=(MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_AB_SCHEDULE=paired-fp64
  MESH_SPECIALIZE_NVFP4_DECODE_SCHEDULE=prmt MESH_SPECIALIZE_ATTENTION_PROFILE=staged-fp64
  MESH_SPECIALIZE_STAGED_FP64_SCHEDULE=prefix-parallel-v2)
declare -A cand
cand[control]="MESH_SPECIALIZE_FP8_DECODE_SCHEDULE=vector16 MESH_SPECIALIZE_FP8_QUANTIZE_SCHEDULE=reuse-input"
cand[fp8a16]="MESH_SPECIALIZE_FP8_DECODE_SCHEDULE=a16"
cand[swiglu]="MESH_SPECIALIZE_FP8_DECODE_SCHEDULE=vector16 MESH_SPECIALIZE_FP8_QUANTIZE_SCHEDULE=reuse-input MESH_SPECIALIZE_NVFP4_SWIGLU_SCHEDULE=a16"
cand[both]="MESH_SPECIALIZE_FP8_DECODE_SCHEDULE=a16 MESH_SPECIALIZE_NVFP4_SWIGLU_SCHEDULE=a16"
ctl="${cand[control]}"
cand[wide]="$ctl MESH_SPECIALIZE_NVFP4_PROFILE=wide-prefill"
cand[gdnchunk]="$ctl MESH_SPECIALIZE_GDN_PREFILL_SCHEDULE=chunked"
cand[kvfp8]="$ctl MESH_SPECIALIZE_KV_DTYPE=fp8"
cand[gdnninfer]="$ctl MESH_SPECIALIZE_GDN_DECODE_SCHEDULE=ninfer"
cand[portsall]="MESH_SPECIALIZE_FP8_DECODE_SCHEDULE=a16 MESH_SPECIALIZE_GDN_DECODE_SCHEDULE=ninfer"
cand[portssplit]="${cand[portsall]} MESH_SPECIALIZE_ATTENTION_PROFILE=split-decode"
cand[portskv]="${cand[portsall]} MESH_SPECIALIZE_KV_DTYPE=fp8"
cand[portsswiglu]="${cand[portssplit]} MESH_SPECIALIZE_NVFP4_SWIGLU_SCHEDULE=a16"
cand[defaults]=""
cand[defwide]="MESH_SPECIALIZE_NVFP4_PROFILE=wide-prefill"
cand[defnative]="MESH_SPECIALIZE_FP8_PROFILE=native-prefill"
cand[defnshort]="MESH_SPECIALIZE_FP8_PROFILE=native-prefill-short"
cand[defres]="MESH_SPECIALIZE_FP8_RESIDUAL_SCHEDULE=fused"
cand[defprompt]="MESH_SPECIALIZE_PROMPT_ATTENTION=ninfer"
cand[defboth]="MESH_SPECIALIZE_FP8_RESIDUAL_SCHEDULE=fused MESH_SPECIALIZE_PROMPT_ATTENTION=ninfer"
cand[deffus]="MESH_SPECIALIZE_GDN_FUSION_SCHEDULE=ninfer"
cand[defgdnc]="MESH_SPECIALIZE_GDN_PREFILL_SCHEDULE=chunked"
cand[defmma]="MESH_SPECIALIZE_HEAD_SCHEDULE=mma"
cand[defgraph]="MESH_SPECIALIZE_DECODE_GRAPH=on"
cand[defboth2]="MESH_SPECIALIZE_HEAD_SCHEDULE=mma MESH_SPECIALIZE_DECODE_GRAPH=on"
cand[defold]="MESH_SPECIALIZE_HEAD_SCHEDULE=gemv MESH_SPECIALIZE_GDN_FUSION_SCHEDULE=separate MESH_SPECIALIZE_NVFP4_SWIGLU_SCHEDULE=separate"
cand[defa8]="MESH_SPECIALIZE_FP8_PREFILL_SCHEDULE=ninfer"
cand[defa4]="MESH_SPECIALIZE_NVFP4_PREFILL_SCHEDULE=ninfer"
cand[defmmap]="MESH_SPECIALIZE_FP8_PREFILL_SCHEDULE=ninfer MESH_SPECIALIZE_NVFP4_PREFILL_SCHEDULE=ninfer"
cand[defgdnn]="MESH_SPECIALIZE_GDN_PREFILL_SCHEDULE=ninfer"
cand[defgats]="MESH_SPECIALIZE_GDN_GATING_SCHEDULE=split"
cand[defswig]="MESH_SPECIALIZE_NVFP4_SWIGLU_PREFILL_SCHEDULE=split"
cand[defconv]="MESH_SPECIALIZE_GDN_CONV_PREFILL_SCHEDULE=split MESH_SPECIALIZE_GDN_NORM_PREFILL_SCHEDULE=split"
cand[deflinadd]="MESH_SPECIALIZE_NVFP4_LINEAR_ADD_PREFILL_SCHEDULE=split"
cand[defqwarp]="MESH_SPECIALIZE_NVFP4_QUANTIZE_SCHEDULE=warp"
cand[deffsw]="MESH_SPECIALIZE_FP8_SWIGLU_PREFILL_SCHEDULE=split"
cand[deft256]="MESH_SPECIALIZE_NVFP4_A4_TILE=t256"
cand[defspec1]="MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_SPECULATION=mtp1"
cand[defspec4]="MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_SPECULATION=mtp4"
cand[defspec4q]="MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_SPECULATION=mtp4 MESH_SPECIALIZE_NVFP4_QUANTIZE_SCHEDULE=warp"
cand[defolda]="MESH_SPECIALIZE_HEAD_SCHEDULE=mma"
cand[defbata]="MESH_SPECIALIZE_GDN_GATING_SCHEDULE=ninfer MESH_SPECIALIZE_VERIFY_ATTENTION_SCHEDULE=fine"
cand[defspec1a]="MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_SPECULATION=mtp1 MESH_SPECIALIZE_GDN_GATING_SCHEDULE=ninfer MESH_SPECIALIZE_VERIFY_ATTENTION_SCHEDULE=fine"
cand[defspec4a]="MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_SPECULATION=mtp4 MESH_SPECIALIZE_GDN_GATING_SCHEDULE=ninfer MESH_SPECIALIZE_VERIFY_ATTENTION_SCHEDULE=fine"
cand[defspec4old]="MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_SPECULATION=mtp4 MESH_SPECIALIZE_HEAD_SCHEDULE=mma"
order=(${ORDER:-control fp8a16 swiglu both})

run_one() { # name prompt round
  local name="$1-$2-r$3"
  # shellcheck disable=SC2086
  local pre=("${base[@]}"); case "$1" in def*) pre=();; esac;
  env "${pre[@]}" ${cand[$1]} systemd-run --user --scope --quiet --unit "bench-$name-$(date +%s)" \
    -p MemoryMax=8G -p MemorySwapMax=0 timeout --kill-after=30s 1200 \
    "$xtask" specialize qwen-model-bench --artifact "$artifact" \
    --tokens "$(cat "$work/tokens-$2.txt")" --output-tokens 256 --repetitions 2 \
    --ptx "$ptx" --device 0 --output "$trial/$name.json" > "$trial/$name.log" 2>&1
  echo "$name exit=$?" >> "$trial/exits.txt"
}
for prompt in story-128 pg19-512; do
  for c in "${order[@]}"; do run_one "$c" "$prompt" 1; done
  for ((i=${#order[@]}-1; i>=0; i--)); do run_one "${order[$i]}" "$prompt" 2; done
done
sha256sum "$xtask" "$ptx" "$work/tokens-story-128.txt" "$work/tokens-pg19-512.txt" "$0" > hashes-after.txt
echo done > finished.txt
