#!/usr/bin/env bash
R=/home/ndizazzo/dev/mesh/worktrees/prefill-p2b-20261023
X="$R/bundle/xtask"; P="$R/bundle/probes.ptx"; A=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w 7200 9 || { echo "M2 profile lock-timeout"; exit 98; }
for arm in off on; do
  extra=""; [ $arm = on ] && extra="MESH_SPECIALIZE_PREFILL_SMALL_KERNELS=on"
  env -i HOME="$HOME" PATH="$PATH" CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_KV_DTYPE=fp8 MESH_SPECIALIZE_SPECULATION=off \
    MESH_SPECIALIZE_SESSION_ZERO=device MESH_SPECIALIZE_KV_FP8_VERIFY_MMA=on MESH_SPECIALIZE_KV_FP8_GROUPED=on MESH_SPECIALIZE_KV_FP8_PROMPT_MMA=on $extra \
    MESH_SPECIALIZE_STREAM_PROFILE=prefill MESH_SPECIALIZE_PROFILE_MAX_LAUNCHES=262144 \
    timeout 3600 "$X" specialize qwen-model-bench --artifact "$A" --tokens "@$R/run/wiki-32k.txt" --output-tokens 2 \
    --repetitions 1 --ptx "$P" --device 0 --output "$R/run/profile-p2b-$arm-fp8-wiki-32k.json" --capacity 40960 \
    > "$R/run/profile-p2b-$arm-fp8-wiki-32k.log" 2>&1
  echo "M2 profile-$arm rc=$?"
done
