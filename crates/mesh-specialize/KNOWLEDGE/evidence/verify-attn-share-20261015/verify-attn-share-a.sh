#!/usr/bin/env bash
set -Eeuo pipefail
V=/home/ndizazzo/dev/mesh/worktrees/item23-score-b-20261014.8CfYnT
OUT=$V/verify-attn-share-a
mkdir "$OUT"
exec >"$V/verify-attn-share-a.console.log" 2>&1
export OUT PATH=/usr/local/cuda/bin:/opt/cuda-12.8/bin:$PATH CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1
ACTIVE=()
cleanup() {
  rc=$?
  trap - EXIT INT TERM HUP
  set +e
  for unit in "${ACTIVE[@]}"; do systemctl --user start "$unit"; done
  health=000
  for attempt in $(seq 1 180); do
    health=$(curl --max-time 3 -s -o /dev/null -w '%{http_code}' http://127.0.0.1:1235/health)
    if [[ $health == 200 ]]; then break; fi
    sleep 2
  done
  python3 - "$rc" "$health" <<'PY'
import json,os,sys,subprocess,time
from pathlib import Path
o=Path(os.environ['OUT']); rc=int(sys.argv[1]); health=sys.argv[2]
states={u:subprocess.run(['systemctl','--user','is-active',u],capture_output=True,text=True).stdout.strip() for u in ['ninfer-qwen38.service','battlecity-comfy.service']}
before=json.loads((o/'services-before.json').read_text()) if (o/'services-before.json').exists() else {}
restored=all(states[u]==s for u,s in before.items()) and health=='200'
if not restored: rc=99
(o/'cleanup.json').write_text(json.dumps(dict(services_before=before,services_after=states,health_http=health,restored=restored),indent=2)+'\n')
(o/'task-exit.json').write_text(json.dumps(dict(exit_code=rc,workload_exit_code=int(sys.argv[1]),finished=time.strftime('%FT%T')),indent=2)+'\n')
if not (o/'share.json').exists():
 (o/'share.json').write_text(json.dumps({'status':'FAILED','exit_code':rc})+'\n')
 (o/'share.md').write_text('Measurement failed. See console and raw logs.\n')
PY
  final_rc=$(python3 -c 'import json,os; print(json.load(open(os.environ["OUT"]+"/task-exit.json"))["exit_code"])')
  printf 'EXIT=%s\n' "$final_rc"
  exit "$final_rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w 7200 9
python3 - <<'PY'
import json,os,subprocess,hashlib
from pathlib import Path
o=Path(os.environ['OUT']);v=o.parent
pairs=[(v/'bundle/xtask','16dc5aad3df36bb8e37965ea1e24f9cc4e975622010e91690f85a0f0a489c918'),(v/'bundle/probes.ptx','f1b02ffbf069f8e6696f0c32bad4cd5e8a426f88027c0f2df8fded0e78646330'),(Path('/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer'),'74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82')]
receipts=[]
for p,e in pairs:
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 receipts.append(dict(path=str(p),expected=e,actual=h.hexdigest()))
(o/'hash-verification.json').write_text(json.dumps(receipts,indent=2)+'\n')
assert all(x['expected']==x['actual'] for x in receipts),'hash mismatch'
states={u:subprocess.run(['systemctl','--user','is-active',u],capture_output=True,text=True).stdout.strip() for u in ['ninfer-qwen38.service','battlecity-comfy.service']}
(o/'services-before.json').write_text(json.dumps(states,indent=2)+'\n')
PY
for unit in ninfer-qwen38.service battlecity-comfy.service; do
  if systemctl --user is-active --quiet "$unit"; then ACTIVE+=("$unit"); fi
done
for unit in "${ACTIVE[@]}"; do systemctl --user stop "$unit"; done
python3 - <<'PY'
import os,json,subprocess,hashlib,signal,time,sqlite3,statistics,traceback
from pathlib import Path
o=Path(os.environ['OUT']);v=o.parent; child=None
def write(n,x): (o/n).write_text(json.dumps(x,indent=2)+'\n')
def stop():
 global child
 if child is not None and child.poll() is None:
  os.killpg(child.pid,signal.SIGTERM)
  try: child.wait(timeout=30)
  except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
 child=None
def interrupted(s,f):raise SystemExit(128+s)
for s in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):signal.signal(s,interrupted)
def run(tag,cmd,env):
 global child
 print('RUN',tag,time.strftime('%FT%T'),flush=True);write(tag+'.argv.json',cmd)
 with (o/(tag+'.log')).open('w') as f:
  child=subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
  try: rc=child.wait(timeout=1800)
  finally:stop()
 if rc:raise RuntimeError(f'{tag}: rc={rc}')
 print('DONE',tag,flush=True)
try:
 for _ in range(30):
  p=subprocess.run(['nvidia-smi','-i','0','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader'],capture_output=True,text=True)
  (o/'gpu0-exclusive.csv').write_text(p.stdout)
  if p.returncode==0 and not p.stdout.strip():break
  time.sleep(1)
 else:raise RuntimeError('GPU0 not exclusive')
 (o/'device.csv').write_text(subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=index,name,uuid,driver_version','--format=csv'],text=True))
 src=Path('/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927/matched-prompts.json');d=json.loads(src.read_text());(o/'inputs').mkdir();inputs=[]
 for name,n in [('pg19-8k',8192),('wiki-32k',32767)]:
  ids=next(x['tokens'] for x in d['prompts'] if x['name']==name);assert len(ids)==n
  p=o/'inputs'/f'{n}.txt';p.write_text(','.join(map(str,ids))+'\n');inputs.append(dict(name=name,tokens=n,path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
 write('inputs.json',dict(source=str(src),source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),prompts=inputs))
 env={k:x for k,x in os.environ.items() if not k.startswith('MESH_SPECIALIZE_')};env.update(MESH_SPECIALIZE_SPECULATION='mtp4',MESH_SPECIALIZE_KV_DTYPE='bf16')
 nsys='/opt/cuda-12.8/nsight-systems-2024.6.2/bin/nsys'
 samples=[]
 for n in (8192,32767):
  for rep in (1,2,3):
   for arm in ('graph','eager-nsys'):
    tag=f'{n}-rep{rep}-{arm}';e=env.copy()
    if arm=='eager-nsys':e.update(MESH_SPECIALIZE_DECODE_GRAPH='off',MESH_SPECIALIZE_VERIFY_GRAPH='off')
    write(tag+'.env.json',e)
    cmd=[str(v/'bundle/xtask'),'specialize','qwen-model-bench','--artifact','/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer','--tokens','@'+str(o/'inputs'/f'{n}.txt'),'--output-tokens','256','--repetitions','1','--ptx',str(v/'bundle/probes.ptx'),'--device','0','--output',str(o/(tag+'.json')),'--capacity','40960']
    if arm=='eager-nsys':cmd=[nsys,'profile','--trace=cuda','--sample=none','--cpuctxsw=none','--output='+str(o/tag),*cmd]
    run(tag,cmd,e)
    q=json.loads((o/(tag+'.json')).read_text());r=q['repetitions'][0];s=r['speculation']
    assert q['completed'] and q['speculation_mode']=='mtp4' and q['configured_capacity']==40960 and len(r['generated_token_ids'])==256
    assert q['execution']['stream_forward']['kv_dtype']=='bf16' and q['ptx_sha256']=='f1b02ffbf069f8e6696f0c32bad4cd5e8a426f88027c0f2df8fded0e78646330'
    sample=dict(input_tokens=n,rep=rep,arm=arm,rounds=s['rounds'],decode_ms=r['decode_total_seconds']*1000,tok_s=r['decode_tokens_per_second'],phase_ms={k:x*1000 for k,x in s['phase_seconds'].items()},accepted_per_round=s['accepted_per_round'],generated=r['generated_token_ids'])
    if arm=='eager-nsys':
     run(tag+'-export',[nsys,'export','--type=sqlite','--output='+str(o/(tag+'.sqlite')),str(o/(tag+'.nsys-rep'))],e)
     c=sqlite3.connect(o/(tag+'.sqlite'))
     rows=c.execute('SELECT s.value,k.start,k.end,k.gridX,k.gridY,k.gridZ,k.streamId FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.demangledName=s.id ORDER BY k.start').fetchall();c.close()
     write(tag+'-kernels.json',rows)
    samples.append(sample);write('samples.json',samples)
 print('MEASUREMENTS_COMPLETE',flush=True)
except BaseException as e:
 write('runner-error.json',dict(error=repr(e),traceback=traceback.format_exc()));raise
finally:stop()
PY
python3 "$V/verify-attn-share-analyze-a.py"
