#!/usr/bin/env bash
set -Eeuo pipefail
V=/home/ndizazzo/dev/mesh/worktrees/item23-score-b-20261014.8CfYnT
OUT=$V/decode-budget-a
mkdir "$OUT"
exec >"$V/decode-budget-a.console.log" 2>&1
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
c={'active_at_start':sys.argv[1:], 'final_services':states, 'restore_rc':int(os.environ['CLEANUP_RC']), 'health_http_code':os.environ['HEALTH']}
(p/'cleanup.json').write_text(json.dumps(c,indent=2)+'\n')
rc=int(os.environ['TASK_RC'])
if rc==0 and (c['restore_rc'] or c['health_http_code']!='200' or any(states[u]!='active' for u in sys.argv[1:])): rc=90
(p/'task-exit.json').write_text(json.dumps({'exit_code':rc,'workload_exit_code':int(os.environ['TASK_RC']),'finished_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()},indent=2)+'\n')
PY
  final_rc=$(python3 -c 'import json,os; print(json.load(open(os.environ["OUT"]+"/task-exit.json"))["exit_code"])')
  printf 'EXIT=%s\n' "$final_rc"
  exit "$final_rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w 7200 9
python3 - <<'PY'
import json, os, pathlib, subprocess
p=pathlib.Path(os.environ['OUT'])
states={u:subprocess.run(['systemctl','--user','is-active',u],capture_output=True,text=True).stdout.strip() for u in ['ninfer-qwen38.service','battlecity-comfy.service']}
(p/'services-before.json').write_text(json.dumps(states,indent=2)+'\n')
PY
if systemctl --user is-active --quiet ninfer-qwen38.service; then ACTIVE+=(ninfer-qwen38.service); fi
printf '%s  %s\n' 16dc5aad3df36bb8e37965ea1e24f9cc4e975622010e91690f85a0f0a489c918 "$V/bundle/xtask" f1b02ffbf069f8e6696f0c32bad4cd5e8a426f88027c0f2df8fded0e78646330 "$V/bundle/probes.ptx" 74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82 /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer | sha256sum -c - | tee "$OUT/hash-verification.txt"
for unit in "${ACTIVE[@]}"; do systemctl --user stop "$unit"; done
for name in $(compgen -e); do
  if [[ $name == MESH_SPECIALIZE_* ]]; then unset "$name"; fi
done
export MESH_SPECIALIZE_SPECULATION=off MESH_SPECIALIZE_KV_DTYPE=bf16
env | sort >"$OUT/environment.txt"
nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv >"$OUT/gpus.csv"
nvidia-smi >"$OUT/gpu-before.txt"
python3 - <<'PY'
import json, pathlib, os, hashlib
p=pathlib.Path(os.environ['OUT']); (p/'inputs').mkdir()
src=pathlib.Path('/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927/matched-prompts.json')
d=json.loads(src.read_text()); receipts=[]
for name,n in [('pg19-512',512),('wiki-2k',2048),('pg19-8k',8192),('wiki-32k',32767)]:
    item=next(x for x in d['prompts'] if x['name']==name); assert len(item['tokens'])==n
    f=p/'inputs'/f'{n}.txt'; f.write_text(','.join(map(str,item['tokens']))+'\n')
    receipts.append({'name':name,'tokens':n,'path':str(f),'sha256':hashlib.sha256(f.read_bytes()).hexdigest()})
(p/'inputs.json').write_text(json.dumps({'source':str(src),'source_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'prompts':receipts},indent=2)+'\n')
PY
for length in 512 2048 8192 32767; do
  for rep in 1 2 3; do
    for arm in graph eager; do
      if [[ $arm == graph ]]; then
        export MESH_SPECIALIZE_DECODE_GRAPH=on MESH_SPECIALIZE_STREAM_PROFILE=off
      else
        export MESH_SPECIALIZE_DECODE_GRAPH=off MESH_SPECIALIZE_STREAM_PROFILE=decode
      fi
      printf 'START length=%s rep=%s arm=%s time=%s\n' "$length" "$rep" "$arm" "$(date -Is)"
      env | sort >"$OUT/$length-rep$rep-$arm.env"
      timeout --signal=TERM --kill-after=30s 600s "$V/bundle/xtask" specialize qwen-model-bench --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer --tokens "@$OUT/inputs/$length.txt" --output-tokens 256 --repetitions 1 --ptx "$V/bundle/probes.ptx" --device 0 --output "$OUT/$length-rep$rep-$arm.json" --capacity 40960 >"$OUT/$length-rep$rep-$arm.log" 2>&1
      printf 'DONE length=%s rep=%s arm=%s time=%s\n' "$length" "$rep" "$arm" "$(date -Is)"
    done
  done
done
nvidia-smi >"$OUT/gpu-after.txt"
