#!/usr/bin/env bash
# closeout-carrack.sh ROOT NINFER_DEV: run on Carrack after the final stage exits.
# Refuses while any stage-3 chain process or the GPU lock holder is alive. Writes ROOT/closeout-receipt.txt.
set -uo pipefail
ROOT=$1; NI=$2
out="$ROOT/closeout-receipt.txt"
if pgrep -f "stage3-20261024/(qual|qual2|qual3|qualF)/(chain2|pass2-wait2|pass3-wait|final-wait)\.sh" >/dev/null; then
  echo "CLOSEOUT refused: a stage-3 chain process is still running"; exit 2
fi
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -n 9 || { echo "CLOSEOUT refused: GPU0 lock held"; exit 2; }
exec 9>&-
{
  printf 'closeout %s\n' "$(date --iso-8601=seconds)"
  printf '## services (expected inactive before and after)\n'
  for u in ninfer-qwen38.service battlecity-comfy.service; do printf '%s %s\n' "$u" "$(systemctl --user is-active $u)"; done
  printf '## containers before restore\n'; docker ps -a --format '{{.Names}} {{.Status}}'
  docker start comfyui-mcp >/dev/null && printf 'comfyui-mcp started\n'
  sleep 5
  printf '## containers after restore\n'; docker ps -a --format '{{.Names}} {{.Status}}'
  printf '## GPU0\n'; nvidia-smi -i 0 --query-gpu=memory.used,utilization.gpu --format=csv,noheader
  printf '## sizes before removal\n'; du -sh "$ROOT"/* "$NI" 2>/dev/null
} > "$out" 2>&1
cat "$out"
