#!/usr/bin/env bash
set -uo pipefail
R=/home/ndizazzo/dev/mesh/worktrees/prefill-p2b-20261023
exec >>"$R/chain.console.log" 2>&1
export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin"
printf 'P2B start %s\n' "$(date --iso-8601=seconds)"
rc=0; TEST_FILTERS="prefill_small" bash "$R/build.sh" "$R" || rc=$?
printf 'P2B build rc=%s exit=%s\n' "$rc" "$(cat "$R/build.exit" 2>/dev/null)"
[ "$(cat "$R/build.exit" 2>/dev/null)" = 0 ] || { printf 'P2B_EXIT build-failed\n'; exit 1; }
mkdir -p "$R/run"
for p in pg19-8k wiki-32k; do cp /home/ndizazzo/dev/mesh/worktrees/prefill-lanes-20261023/run/$p.txt "$R/run/"; done
for u in ninfer-qwen38.service battlecity-comfy.service; do printf '%s %s\n' "$u" "$(systemctl --user is-active $u)"; done > "$R/services-before.txt"
exec 9>/tmp/mesh-specialize-gpu0.lock
printf 'P2B waiting-for-lock %s\n' "$(date --iso-8601=seconds)"
flock -w 43200 9 || { printf 'P2B lock-timeout\n'; exit 98; }
printf 'P2B lock-acquired %s\n' "$(date --iso-8601=seconds)"
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
[ "$free" -ge 30000 ] || { printf 'P2B gpu-busy free_mib=%s\n' "$free"; exit 97; }
A=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
X="$R/bundle/xtask"; P="$R/bundle/probes.ptx"
env -i HOME="$HOME" PATH="$PATH" CUDA_VISIBLE_DEVICES=0 timeout 1800 "$X" specialize prefill-small-kernels-check --ptx "$P" --device 0 --output "$R/run/op-prefill_small_kernels.json" > "$R/run/op-prefill_small_kernels.log" 2>&1
printf 'P2B op rc=%s\n' "$?"
while read -r name kv prompt ntok arms; do
  [ -z "$name" ] && continue
  rc=0; python3 -u "$R/iso.py" "$R" "$name" "$kv" "$prompt" "$ntok" $arms >> "$R/iso.console.log" 2>&1 || rc=$?
  printf 'P2B iso-%s rc=%s\n' "$name" "$rc"
done < "$R/iso-specs.txt"
for u in ninfer-qwen38.service battlecity-comfy.service; do printf '%s %s\n' "$u" "$(systemctl --user is-active $u)"; done > "$R/services-after.txt"
printf 'P2B_EXIT %s\n' "$(date --iso-8601=seconds)"
