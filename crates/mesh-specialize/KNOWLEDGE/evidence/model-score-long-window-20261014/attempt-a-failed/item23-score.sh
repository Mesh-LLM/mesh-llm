#!/usr/bin/env bash
set -Eeuo pipefail
export PATH="/usr/local/cuda/bin:/opt/cuda/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1
exec python3 - <<'PY'
import fcntl, hashlib, json, os, signal, subprocess, time
from pathlib import Path
U=Path('/home/ndizazzo/dev/mesh/worktrees/item23-score-20261014.2Q6TWB')
T=Path('/home/ndizazzo/dev/mesh/worktrees/teacher-build-20261014.l6ojAZ')
O=U/'item23-score'
O.mkdir(exist_ok=False)
UNITS=['ninfer-qwen38.service','battlecity-comfy.service']
MODEL='/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer'
STREAMS='/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927/ppl-slice-streams.json'
KEY='MESH_SPECIALIZE_SCORE_FORWARD_ROWS'
initial={}; scopes=[]; locked=False; child=None; rc=0
result={'test_chunk_coverage':'NOT RUN','identity_512':'NOT RUN','score_4096':'NOT RUN','score_8192':'NOT RUN','chunk_invariance_4096':'NOT RUN','forward_rows_env':KEY,'flag_policy':'all other MESH_SPECIALIZE_* unset, OFF/default'}
def write(p,q): Path(p).write_text(json.dumps(q,indent=2,allow_nan=False)+'\n')
def load(p): return json.loads(Path(p).read_text())
def call(args): return subprocess.run(args,capture_output=True,text=True)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''): h.update(b)
 return h.hexdigest()
def interrupt(sig,frame): raise SystemExit(128+sig)
for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP): signal.signal(sig,interrupt)
def stop_child():
 global child
 if child is not None:
  if child.poll() is None:
   try: os.killpg(child.pid,signal.SIGTERM)
   except ProcessLookupError: pass
   try: child.wait(timeout=30)
   except subprocess.TimeoutExpired:
    os.killpg(child.pid,signal.SIGKILL); child.wait(timeout=30)
  child=None
def run(tag,bundle,context,stride,rows=None):
 global child
 dest=O/tag
 env={k:v for k,v in os.environ.items() if not k.startswith('MESH_SPECIALIZE_')}
 additions={'CUDA_VISIBLE_DEVICES':'0','MESH_SPECIALIZE_SCORE_LOGITS_HASH':'on'}
 if rows is not None: additions[KEY]=str(rows)
 env.update(additions)
 scope=f'item23-{tag}-{os.getpid()}.scope'; scopes.append(scope)
 cmd=['systemd-run','--user','--scope','--unit='+scope,'-p','MemoryMax=48G','timeout','--kill-after=30s','7200',str(bundle/'xtask'),'specialize','qwen-model-score','--artifact',MODEL,'--streams',STREAMS,'--context',str(context),'--stride',str(stride),'--ptx',str(bundle/'probes.ptx'),'--device','0','--output',str(dest)]
 print('RUN',tag,time.strftime('%FT%T'),flush=True)
 started=time.monotonic()
 with (O/f'{tag}.log').open('w') as log:
  child=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  code=child.wait()
 stop_child()
 write(O/f'{tag}.run.json',{'rc':code,'seconds':time.monotonic()-started,'environment':additions,'argv':cmd,'xtask_sha256':sha(bundle/'xtask'),'ptx_sha256':sha(bundle/'probes.ptx')})
 print('DONE',tag,'rc='+str(code),flush=True)
 if code!=0: raise RuntimeError(f'{tag} failed rc={code}, see {O}/{tag}.log')
 q=load(dest/'manifest.json')
 if q.get('all_passed') is not True: raise RuntimeError(f'{tag}: scorer checks failed')
 write(O/f'{tag}.metrics.json',{'overall':q['overall'],'streams':[{k:v for k,v in s.items() if k in ('id','total_nll','mean_nll','ppl','perplexity','scored_tokens','full_logits_sha256')} for s in q['streams']]})
 return q
def compare(a,b,tag):
 filt='{overall, streams: [.streams[] | {id,total_nll,full_logits_sha256}]}'
 for name in (a,b):
  p=call(['jq',filt,str(O/name/'manifest.json')])
  if p.returncode: raise RuntimeError(p.stderr)
  (O/f'{name}.identity.json').write_text(p.stdout)
 diff=call(['diff','-u',str(O/f'{a}.identity.json'),str(O/f'{b}.identity.json')])
 (O/f'{tag}.diff').write_text(diff.stdout+diff.stderr)
 aa={p.relative_to(O/a).as_posix():p for p in (O/a).rglob('*.scores.bin')}
 bb={p.relative_to(O/b).as_posix():p for p in (O/b).rglob('*.scores.bin')}
 pairs=[]
 for name in sorted(aa.keys() & bb.keys()):
  cmp=call(['cmp',str(aa[name]),str(bb[name])])
  pairs.append({'file':name,'cmp_rc':cmp.returncode,'old_sha256':sha(aa[name]),'new_sha256':sha(bb[name])})
 qa=load(O/a/'manifest.json');qb=load(O/b/'manifest.json')
 deltas=[abs(x['total_nll']-y['total_nll']) for x,y in zip(qa['streams'],qb['streams'])]
 deltas.append(abs(qa['overall']['total_nll']-qb['overall']['total_nll']))
 eq=diff.returncode==0 and bool(pairs) and aa.keys()==bb.keys() and all(p['cmp_rc']==0 for p in pairs)
 evidence={'bit_identical':eq,'diff_rc':diff.returncode,'scores_file_sets_equal':aa.keys()==bb.keys(),'score_pairs':pairs,'max_abs_delta_total_nll':max(deltas),'status':'PASS' if eq else 'FAIL'}
 write(O/f'{tag}.comparison.json',evidence)
 return evidence
try:
 if int((U/'build.rc').read_text())!=0 or int((U/'tests/tests.rc').read_text())!=0: raise RuntimeError('build/tests not passing')
 log=(U/'tests/long_window_chunks_cover_every_scored_position_once.log').read_text()
 if 'long_window_chunks_cover_every_scored_position_once ... ok' not in log: raise RuntimeError('coverage test did not run')
 result['test_chunk_coverage']='PASS'
 hashes={f'{role}_{kind}':sha(root/'bundle'/kind) for role,root in [('old',T),('new',U)] for kind in ('xtask','probes.ptx')}
 if hashes['old_xtask']!='acab92e55ffb01ef66c9181a39674bf7c958b56c9bb75784512b650a4e11a8cf': raise RuntimeError('old binary hash mismatch')
 result['hashes']=hashes;result['ptx_hashes_equal']=hashes['old_probes.ptx']==hashes['new_probes.ptx']
 result['streams_sha256']=sha(STREAMS)
 write(O/'result.json',result)
 lock=open('/tmp/mesh-specialize-gpu0.lock','w')
 while True:
  try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
  except BlockingIOError:
   print('GPU_LOCK_BUSY waiting 300s',flush=True);time.sleep(300)
 locked=True
 for unit in UNITS:
  initial[unit]=call(['systemctl','--user','is-active',unit]).stdout.strip()
  if initial[unit] not in ('active','inactive','failed'): raise RuntimeError('unrecognized service state')
 write(O/'services-before.json',initial)
 for unit,state in initial.items():
  if state=='active': subprocess.run(['systemctl','--user','stop',unit],check=True)
 for attempt in range(30):
  apps=call(['nvidia-smi','-i','0','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader'])
  (O/'gpu0-exclusive.csv').write_text(apps.stdout)
  if apps.returncode==0 and not apps.stdout.strip(): break
  time.sleep(1)
 else: raise RuntimeError('GPU0 not exclusive')
 (O/'device.csv').write_text(call(['nvidia-smi','-i','0','--query-gpu=index,name,uuid,driver_version,memory.used','--format=csv']).stdout)
 run('old-512',T/'bundle',512,256)
 run('new-512',U/'bundle',512,256)
 result['identity_512']=compare('old-512','new-512','identity-512')['status'];write(O/'result.json',result)
 for tag,ctx,stride,rows,key in [('new-4096-2048',4096,2048,2048,'score_4096'),('new-8192-2048',8192,4096,2048,'score_8192'),('new-4096-default',4096,2048,None,None)]:
  q=run(tag,U/'bundle',ctx,stride,rows)
  result.setdefault('metrics',{})[tag]={'overall':q['overall'],'streams':[{k:v for k,v in s.items() if k in ('id','total_nll','mean_nll','ppl','perplexity','scored_tokens','full_logits_sha256')} for s in q['streams']],'all_passed':q['all_passed'],'all_passed_scope':q.get('all_passed_scope'),'forward_rows':q.get('forward_rows')}
  if key: result[key]='PASS'
  write(O/'result.json',result)
 comparison=compare('new-4096-2048','new-4096-default','chunk-invariance-4096')
 result['chunk_invariance_4096']=comparison;write(O/'result.json',result)
 if result['identity_512']!='PASS' or not comparison['bit_identical']: rc=1
except SystemExit as e: rc=int(e.code or 0)
except BaseException as e:
 rc=2;write(O/'runner-error.json',{'error':repr(e)});print('RUNNER_ERROR',repr(e),flush=True)
finally:
 for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP): signal.signal(sig,signal.SIG_IGN)
 stopped=True
 try:
  for scope in scopes: call(['systemctl','--user','stop',scope])
  stop_child()
 except Exception: stopped=False
 restored=stopped;health=0
 if locked and stopped:
  for unit,state in initial.items():
   if state=='active' and call(['systemctl','--user','start',unit]).returncode!=0: restored=False
  for attempt in range(180):
   response=call(['curl','-s','-o','/dev/null','-w','%{http_code}','--max-time','2','http://127.0.0.1:1235/health'])
   try: health=int(response.stdout)
   except ValueError: health=0
   if health==200: break
   time.sleep(1)
 after={unit:call(['systemctl','--user','is-active',unit]).stdout.strip() for unit in UNITS}
 if initial and initial!=after: restored=False
 if locked and health!=200: restored=False
 write(O/'cleanup.json',{'restored':restored,'owned_processes_stopped':stopped,'services_before':initial,'services_after':after,'health_http':health})
 if not restored: rc=99
 write(O/'result.json',result)
 write(O/'task-exit.json',{'exit_code':rc,'restored':restored,'finished':time.strftime('%FT%T')})
 print('EXIT='+str(rc),flush=True)
raise SystemExit(rc)
PY
