#!/usr/bin/env bash
set -Eeuo pipefail
T=/home/ndizazzo/dev/mesh/worktrees/teacher-build-20261014.l6ojAZ/bundle
ROOT=${T%/bundle}
OUT=$ROOT/prefill-attribution-a
mkdir -p "$OUT"
exec >"$ROOT/prefill-attribution-a.console.log" 2>&1
export OUT PATH=/usr/local/cuda/bin:$PATH CUDA_VISIBLE_DEVICES=0
ACTIVE=()
cleanup() {
  rc=$?
  trap - EXIT INT TERM
  set +e
  restore_rc=0
  for unit in "${ACTIVE[@]}"; do
    systemctl --user start "$unit"
    start_rc=$?
    if (( start_rc != 0 )); then restore_rc=$start_rc; fi
  done
  health=000
  for attempt in $(seq 1 180); do
    health=$(curl --max-time 3 -s -o /dev/null -w '%{http_code}' http://127.0.0.1:1235/health)
    if [[ $health == 200 ]]; then break; fi
    sleep 2
  done
  export CLEANUP_RC=$restore_rc HEALTH=$health TASK_RC=$rc
  python3 - "${ACTIVE[@]}" <<'PY'
import json, os, pathlib, subprocess, sys, datetime
p=pathlib.Path(os.environ['OUT'])
states={u:subprocess.run(['systemctl','--user','is-active',u],capture_output=True,text=True).stdout.strip() for u in ['ninfer-qwen38.service','battlecity-comfy.service']}
cleanup={'active_at_start':sys.argv[1:], 'final_services':states, 'restore_rc':int(os.environ['CLEANUP_RC']), 'health_http_code':os.environ['HEALTH']}
(p/'cleanup.json').write_text(json.dumps(cleanup,indent=2)+'\n')
rc=int(os.environ['TASK_RC'])
if rc==0 and (cleanup['restore_rc'] or cleanup['health_http_code']!='200' or any(states[u]!='active' for u in sys.argv[1:])): rc=90
(p/'task-exit.json').write_text(json.dumps({'exit_code':rc,'workload_exit_code':int(os.environ['TASK_RC']),'finished_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()},indent=2)+'\n')
PY
  final_rc=$(python3 -c 'import json,os; print(json.load(open(os.environ["OUT"]+"/task-exit.json"))["exit_code"])')
  printf 'EXIT=%s\n' "$final_rc"
  exit "$final_rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
for unit in ninfer-qwen38.service battlecity-comfy.service; do
  if systemctl --user is-active --quiet "$unit"; then ACTIVE+=("$unit"); fi
done
printf '%s\n' "${ACTIVE[@]}" >"$OUT/active-at-start.txt"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w 7200 9
printf '%s  %s\n' acab92e55ffb01ef66c9181a39674bf7c958b56c9bb75784512b650a4e11a8cf "$T/xtask" f1b02ffbf069f8e6696f0c32bad4cd5e8a426f88027c0f2df8fded0e78646330 "$T/probes.ptx" | sha256sum -c - | tee "$OUT/bundle-verification.txt"
for unit in "${ACTIVE[@]}"; do systemctl --user stop "$unit"; done
for name in $(compgen -e); do
  if [[ $name == MESH_SPECIALIZE_* ]]; then unset "$name"; fi
done
export MESH_SPECIALIZE_SPECULATION=off MESH_SPECIALIZE_STREAM_PROFILE=prefill
env | sort >"$OUT/environment.txt"
nvidia-smi --query-gpu=index,name,uuid,memory.total --format=csv >"$OUT/gpus.csv"
for length in 8192 32767; do
  input=/home/ndizazzo/dev/mesh/worktrees/optimization-build-20261013.gx5CMO/qkv-qualification-e/inputs/$length.txt
  if [[ ! -f $input ]]; then input=/home/ndizazzo/dev/mesh/worktrees/optimization-build-20261013.gx5CMO/qkv-qualification-d/inputs/$length.txt; fi
  sha256sum "$input" >>"$OUT/input-sha256.txt"
  python3 - "$input" "$length" <<'PY'
import pathlib,sys
assert len(pathlib.Path(sys.argv[1]).read_text().strip().split(','))==int(sys.argv[2])
PY
  for rep in 1 2 3; do
    printf 'START length=%s rep=%s time=%s\n' "$length" "$rep" "$(date -Is)"
    timeout --signal=TERM --kill-after=30s 360s "$T/xtask" specialize qwen-model-bench --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer --tokens "@$input" --output-tokens 8 --repetitions 1 --ptx "$T/probes.ptx" --device 0 --output "$OUT/$length-rep$rep.json" --capacity 40960
  done
done
