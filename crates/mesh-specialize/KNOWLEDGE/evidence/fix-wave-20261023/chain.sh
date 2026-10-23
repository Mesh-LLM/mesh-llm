#!/usr/bin/env bash
# chain.sh ROOT: one GPU-lock session for the fix wave. Fail-soft between steps; every step prints a CHAIN line.
set -uo pipefail
R=$(cd "$1" && pwd)
export PATH="/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin"
exec >>"$R/chain.console.log" 2>&1
A=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
X="$R/bundle/xtask"; P="$R/bundle/probes.ptx"
printf 'CHAIN start %s\n' "$(date --iso-8601=seconds)"
for u in ninfer-qwen38.service battlecity-comfy.service; do printf '%s %s\n' "$u" "$(systemctl --user is-active $u)"; done > "$R/services-before.txt"
ACTIVE=$(awk '$2=="active"{print $1}' "$R/services-before.txt")
restore(){ for u in $ACTIVE; do systemctl --user start "$u"; done; for u in ninfer-qwen38.service battlecity-comfy.service; do printf '%s %s\n' "$u" "$(systemctl --user is-active $u)"; done > "$R/services-after.txt"; printf 'CHAIN_EXIT %s\n' "$(date --iso-8601=seconds)"; }
trap restore EXIT
for u in $ACTIVE; do systemctl --user stop "$u"; done
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w 7200 9 || { echo 'CHAIN lock-timeout'; exit 98; }
mkdir -p "$R/run"
# 1) F5 model poison checks (not in batch-full's op table)
for kv in ${F5_MODEL_KVS-bf16 fp8}; do
  env -u MESH_SPECIALIZE_SESSION_ZERO MESH_SPECIALIZE_SESSION_ZERO=selective MESH_SPECIALIZE_KV_DTYPE=$kv CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream \
    timeout 3600 "$X" specialize session-zero-model-check --artifact "$A" --ptx "$P" --device 0 --output "$R/run/op-session_zero_model-$kv.json" > "$R/run/op-session_zero_model-$kv.log" 2>&1
  printf 'CHAIN f5-model-%s rc=%s\n' "$kv" "$?"
done
# 2) batch-full: op, selection, identity, quality (lock is already held: batch-full must not re-take it)
rc=0; PHASES=op,selection,identity,quality python3 -u "$R/batch-full.py" "$R" > "$R/batch.console.log" 2>&1 || rc=$?
printf 'CHAIN batch rc=%s\n' "$rc"
# 3) per-flag paired timing
while read -r name kv prompt ntok arms; do
  [ -z "$name" ] && continue
  rc=0; python3 -u "$R/iso.py" "$R" "$name" "$kv" "$prompt" "$ntok" $arms >> "$R/iso.console.log" 2>&1 || rc=$?
  printf 'CHAIN iso-%s rc=%s\n' "$name" "$rc"
done < "$R/iso-specs.txt"
