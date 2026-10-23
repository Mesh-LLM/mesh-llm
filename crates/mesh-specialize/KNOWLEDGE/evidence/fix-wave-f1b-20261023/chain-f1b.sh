#!/usr/bin/env bash
# chain-f1b.sh ROOT: F1b follow-up. Blocks on the GPU lock (held by the main fix-wave chain), then builds
# inside the lock so the build cannot perturb the main chain's paired timing.
set -uo pipefail
R=$(cd "$1" && pwd)
export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin"
exec >>"$R/chain.console.log" 2>&1
printf 'CHAIN f1b queued %s\n' "$(date --iso-8601=seconds)"
for u in ninfer-qwen38.service battlecity-comfy.service; do printf '%s %s\n' "$u" "$(systemctl --user is-active $u)"; done > "$R/services-before.txt"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w 43200 9 || { echo 'CHAIN lock-timeout'; exit 98; }
ACTIVE=$(awk '$2=="active"{print $1}' "$R/services-before.txt")
restore(){ for u in $ACTIVE; do systemctl --user start "$u"; done; for u in ninfer-qwen38.service battlecity-comfy.service; do printf '%s %s\n' "$u" "$(systemctl --user is-active $u)"; done > "$R/services-after.txt"; printf 'CHAIN_EXIT %s\n' "$(date --iso-8601=seconds)"; }
trap restore EXIT
for u in $ACTIVE; do systemctl --user stop "$u"; done
printf 'CHAIN f1b start %s\n' "$(date --iso-8601=seconds)"
rc=0; TEST_FILTERS="kv_fp8_grouped" bash "$R/build.sh" "$R" || rc=$?
printf 'CHAIN f1b build rc=%s exit=%s\n' "$rc" "$(cat "$R/build.exit" 2>/dev/null)"
[ -x "$R/bundle/xtask" ] || exit 1
perl -0pe 's/(\.entry fp8_kv_grouped_mma_decode(?:_position)?\([^)]*\))/$1\n.maxntid 256, 1, 1\n.minnctapersm 2/g; s/(\.entry fp8_kv_grouped_mma_kernel(?:_position)?\([^)]*\))/$1\n.maxntid 256, 1, 1\n.minnctapersm 1/g' "$R/bundle/probes.ptx" > "$R/bundle/probes-bounded.ptx"
ptxas --gpu-name sm_120a --verbose "$R/bundle/probes-bounded.ptx" --output-file "$R/bundle/probes-bounded.cubin" > "$R/ptxas-bounded.txt" 2>&1
printf 'CHAIN f1b ptxas rc=%s\n' "$?"
mkdir -p "$R/run"
rc=0; PHASES=op,quality python3 -u "$R/batch-full.py" "$R" > "$R/batch.console.log" 2>&1 || rc=$?
printf 'CHAIN f1b batch rc=%s\n' "$rc"
while read -r name kv prompt ntok arms; do
  [ -z "$name" ] && continue
  rc=0; python3 -u "$R/iso.py" "$R" "$name" "$kv" "$prompt" "$ntok" $arms >> "$R/iso.console.log" 2>&1 || rc=$?
  printf 'CHAIN iso-%s rc=%s\n' "$name" "$rc"
done < "$R/iso-specs.txt"
