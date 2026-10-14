#!/usr/bin/env bash
set -Eeuo pipefail
V=/home/ndizazzo/dev/mesh/worktrees/item23-score-b-20261014.8CfYnT
export PATH=/usr/local/cuda/bin:/opt/cuda-12.8/nsight-systems-2024.6.2/bin:/opt/cuda-12.8/bin:/usr/bin:/bin
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1
export OUT="$V/fp16v-gap-a"
mkdir "$OUT"
exec >"$V/fp16v-gap-a.console.log" 2>&1
before_n=unknown before_b=unknown locked=0
cleanup() {
  original_rc=$?
  trap - EXIT INT TERM HUP
  set +e
  rc=$original_rc restored=1
  if [ "$before_n" = active ]; then
    systemctl --user start ninfer-qwen38.service
    if [ $? -ne 0 ]; then restored=0; fi
  fi
  if [ "$before_b" = active ]; then
    systemctl --user start battlecity-comfy.service
    if [ $? -ne 0 ]; then restored=0; fi
  fi
  health=000
  if [ "$before_n" = active ]; then
    for i in $(seq 1 120); do
      health=$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 http://127.0.0.1:1235/health)
      if [ "$health" = 200 ]; then break; fi
      sleep 1
    done
    if [ "$health" != 200 ]; then restored=0; fi
  fi
  after_n=$(systemctl --user is-active ninfer-qwen38.service)
  after_b=$(systemctl --user is-active battlecity-comfy.service)
  if [ "$locked" = 1 ]; then
    if [ "$before_n" != "$after_n" ] || [ "$before_b" != "$after_b" ]; then restored=0; fi
  fi
  if [ "$restored" != 1 ]; then rc=99; fi
  python3 - "$rc" "$original_rc" "$restored" "$health" "$before_n" "$before_b" "$after_n" "$after_b" <<'PY'
import json,os,sys,time
from pathlib import Path
o=Path(os.environ['OUT']); rc,original,restored,health,bn,bb,an,ab=sys.argv[1:]
c={'restored':restored=='1','services_before':{'ninfer-qwen38.service':bn,'battlecity-comfy.service':bb},'services_after':{'ninfer-qwen38.service':an,'battlecity-comfy.service':ab},'health_http':int(health or 0),'health_required':bn=='active'}
(o/'cleanup.json').write_text(json.dumps(c,indent=2)+'\n')
(o/'task-exit.json').write_text(json.dumps({'exit_code':int(rc),'measurement_exit_code':int(original),'finished':time.strftime('%FT%T%z'),'restored':c['restored']},indent=2)+'\n')
if not (o/'gap.json').exists():
 (o/'gap.json').write_text(json.dumps({'status':'FAILED','exit_code':int(original),'rows':[],'conversion':{'status':'NOT_MEASURED'}} ,indent=2)+'\n')
 (o/'gap.md').write_text('# FP16 V gap\n\nFAILED. See runner-error.json and console log.\n')
PY
  printf 'EXIT=%s\n' "$rc"
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w 7200 9
locked=1
if before_n=$(systemctl --user is-active ninfer-qwen38.service); then :; fi
if before_b=$(systemctl --user is-active battlecity-comfy.service); then :; fi
printf '%s\n' "ninfer-qwen38.service=$before_n" "battlecity-comfy.service=$before_b" > "$OUT/services-before.txt"
if [ "$before_n" = active ]; then systemctl --user stop ninfer-qwen38.service; fi
if [ "$before_b" = active ]; then systemctl --user stop battlecity-comfy.service; fi
python3 "$V/fp16v-gap-a.py"
