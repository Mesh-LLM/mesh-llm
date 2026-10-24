#!/usr/bin/env bash
# chain.sh ROOT: one GPU-lock session for the prefill lanes. Fail-soft between steps; every step prints a CHAIN line.
set -uo pipefail
R=$(cd "$1" && pwd)
export PATH="/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin"
exec >>"$R/chain.console.log" 2>&1
A=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
X="$R/bundle/xtask"; P="$R/bundle/probes.ptx"
printf 'CHAIN start %s\n' "$(date --iso-8601=seconds)"
for u in ninfer-qwen38.service battlecity-comfy.service; do printf '%s %s\n' "$u" "$(systemctl --user is-active $u)"; done > "$R/services-before.txt"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w 7200 9 || { echo 'CHAIN lock-timeout'; exit 98; }
ACTIVE=$(awk '$2=="active"{print $1}' "$R/services-before.txt")
restore(){ for u in $ACTIVE; do systemctl --user start "$u"; done; for u in ninfer-qwen38.service battlecity-comfy.service; do printf '%s %s\n' "$u" "$(systemctl --user is-active $u)"; done > "$R/services-after.txt"; printf 'CHAIN_EXIT %s\n' "$(date --iso-8601=seconds)"; }
trap restore EXIT
for u in $ACTIVE; do systemctl --user stop "$u"; done
mkdir -p "$R/run"
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
[ "$free" -ge 30000 ] || { printf 'CHAIN gpu-busy free_mib=%s\n' "$free"; nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader; exit 97; }

# 1) ptxas resources for the new kernels
timeout 1200 ptxas -arch=sm_120a -v -o /dev/null "$P" > "$R/ptxas.txt" 2>&1
printf 'CHAIN ptxas rc=%s errors=%s\n' "$?" "$(grep -c -i 'error' "$R/ptxas.txt")"

# 2) batch-full: op, selection, identity, quality (the lock is already held)
rc=0; PHASES=op,selection,identity,quality python3 -u "$R/batch-full.py" "$R" > "$R/batch.console.log" 2>&1 || rc=$?
printf 'CHAIN batch rc=%s\n' "$rc"

# 3) per-flag paired timing (7 AB/BA pairs per arm)
while read -r name kv prompt ntok arms; do
  [ -z "$name" ] && continue
  rc=0; python3 -u "$R/iso.py" "$R" "$name" "$kv" "$prompt" "$ntok" $arms >> "$R/iso.console.log" 2>&1 || rc=$?
  printf 'CHAIN iso-%s rc=%s\n' "$name" "$rc"
done < "$R/iso-specs.txt"

# 4) all-flags prefill profile (speculation off, FP8 and BF16, 8K and 32K) for attribution against NInfer
for kv in fp8 bf16; do for prompt in pg19-8k wiki-32k; do
  extra="MESH_SPECIALIZE_PREFILL_SMALL_KERNELS=on MESH_SPECIALIZE_FP8_SWIGLU_TMA=bulk"
  [ $kv = fp8 ] && extra="$extra MESH_SPECIALIZE_KV_FP8_VERIFY_MMA=on MESH_SPECIALIZE_KV_FP8_GROUPED=on MESH_SPECIALIZE_KV_FP8_PROMPT_MMA=on MESH_SPECIALIZE_KV_FP8_PROMPT_MMA_V2=on"
  rc=0
  env -i HOME="$HOME" PATH="$PATH" CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_KV_DTYPE=$kv MESH_SPECIALIZE_SPECULATION=off \
    MESH_SPECIALIZE_SESSION_ZERO=device $extra MESH_SPECIALIZE_STREAM_PROFILE=prefill MESH_SPECIALIZE_PROFILE_MAX_LAUNCHES=262144 \
    timeout 3600 "$X" specialize qwen-model-bench --artifact "$A" --tokens "@$R/run/$prompt.txt" --output-tokens 2 \
    --repetitions 1 --ptx "$P" --device 0 --output "$R/run/profile-all-$kv-$prompt.json" --capacity 40960 \
    > "$R/run/profile-all-$kv-$prompt.log" 2>&1 || rc=$?
  printf 'CHAIN profile-%s-%s rc=%s\n' "$kv" "$prompt" "$rc"
done; done
exec 9>&-

# 5) matched rerun against NInfer 64d10fbf, fastest cells at 8K and 32K with the new flags (takes the GPU lock itself)
FAST="MESH_SPECIALIZE_SPECULATION=mtp4 MESH_SPECIALIZE_MTP_SESSION_REUSE=on MESH_SPECIALIZE_VERIFY_DOWN_ADD=on MESH_SPECIALIZE_VERIFY_FP8_SWIGLU=on MESH_SPECIALIZE_KV_DTYPE=fp8 MESH_SPECIALIZE_KV_FP8_VERIFY_MMA=on MESH_SPECIALIZE_KV_FP8_GROUPED=on MESH_SPECIALIZE_KV_FP8_PROMPT_MMA=on MESH_SPECIALIZE_SESSION_ZERO=device MESH_SPECIALIZE_KV_FP8_PROMPT_MMA_V2=on MESH_SPECIALIZE_PREFILL_SMALL_KERNELS=on MESH_SPECIALIZE_FP8_SWIGLU_TMA=bulk"
MR="$R/src/crates/mesh-specialize/KNOWLEDGE/evidence/matched-runner-20261017"
rc=0
R="$R/src" OURS_XTASK="$X" PTX="$P" NINFER_XTASK="$X" EXPECTED_NINFER_HEAD=64d10fbf9f8e6bfc79ab0570b94674c5b9997929 \
  REPS=7 FP8_KV_OURS=on CONFIGS="fastest" INPUTS="pg19-8k:8192 wiki-32k:32767" \
  OURS_FASTEST_ENV="$FAST" OURS_FASTEST_LONG_ENV="$FAST" \
  bash "$MR/run-matched.sh" "$R/matched" > "$R/matched.console.log" 2>&1 || rc=$?
printf 'CHAIN matched rc=%s\n' "$rc"
