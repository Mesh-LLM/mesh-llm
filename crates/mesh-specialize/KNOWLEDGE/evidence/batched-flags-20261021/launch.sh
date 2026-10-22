#!/usr/bin/env bash
# usage: launch.sh ROOT  (ROOT holds bundle/, flags.json, batch-full.py, stats/gate/compare tools)
set -Eeuo pipefail
R=$(cd "$1" && pwd)
export PATH="/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin"
exec >>"$R/launch.console.log" 2>&1
printf 'LAUNCH %s\n' "$(date --iso-8601=seconds)"
idle_since=''
while :; do
  util=$(nvidia-smi -i 0 --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -d ' ')
  others=$(nvidia-smi -i 0 --query-compute-apps=process_name --format=csv,noheader | grep -v -c 'ninfer-serve' || true)
  now=$(date +%s)
  if [ "$util" = 0 ] && [ "$others" = 0 ]; then
    idle_since=${idle_since:-$now}
    if [ $((now - idle_since)) -ge 900 ]; then printf 'GPU0_IDLE_15MIN %s\n' "$(date --iso-8601=seconds)"; break; fi
  else
    [ -n "$idle_since" ] && printf 'IDLE_RESET util=%s others=%s %s\n' "$util" "$others" "$(date --iso-8601=seconds)"
    idle_since=''
  fi
  sleep 30
done
mkdir -p "$R/run"
systemctl --user cat ninfer-qwen38.service > "$R/run/ninfer-service.txt" 2>&1 || true
(cd ~/dev/oss/ninfer && git rev-parse HEAD && git status --short) > "$R/run/ninfer-head.txt" 2>&1 || true
exec 9>/tmp/mesh-specialize-gpu0.lock
if flock -w 7200 9; then
  printf 'START_BATCH %s\n' "$(date --iso-8601=seconds)"
  python3 -u "$R/batch-full.py" "$R"
  rc=$?
  printf 'BATCH_EXIT=%s\n' "$rc"
else
  printf 'BATCH_EXIT=98 gpu lock timeout\n'
fi
