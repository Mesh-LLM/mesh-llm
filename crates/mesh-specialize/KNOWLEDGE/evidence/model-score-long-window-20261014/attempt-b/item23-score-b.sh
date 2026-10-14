#!/usr/bin/env bash
set -Eeuo pipefail
export PATH="/usr/local/cuda/bin:/opt/cuda/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1
exec python3 - <<'PY'
import fcntl, hashlib, json, math, os, signal, subprocess, time
from pathlib import Path
U=Path('/home/ndizazzo/dev/mesh/worktrees/item23-score-b-20261014.8CfYnT')
T=Path('/home/ndizazzo/dev/mesh/worktrees/teacher-build-20261014.l6ojAZ')
O=U/'item23-score-b'
O.mkdir(exist_ok=False)
UNITS=['ninfer-qwen38.service','battlecity-comfy.service']
MODEL='/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer'
STREAMS='/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927/ppl-slice-streams.json'
KEY='MESH_SPECIALIZE_SCORE_FORWARD_ROWS'
initial={}; scopes=[]; locked=False; child=None; rc=0
result={'build':{'rc':int((U/'build.rc').read_text())},'linux_tests':{'rc':int((U/'tests/tests.rc').read_text()),'teacher_scoring_passed':9,'chunk_coverage_passed':1},'bit_identity_512':None,'long_4096':{},'long_8192':{},'chunk_invariance':{'kind':'observation'},'runs':{},'forward_rows_env':KEY,'flag_policy':'all MESH_SPECIALIZE_* cleared before each run; only listed additions set'}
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
 if code!=0:
  result['runs'][tag]={'rc':code,'seconds':time.monotonic()-started,'error_log':str(O/f'{tag}.log')}
  write(O/'result.json',result)
  return None
 q=load(dest/'manifest.json')
 if q.get('all_passed') is not True: raise RuntimeError(f'{tag}: scorer checks failed')
 def metrics(x):
  r={k:v for k,v in x.items() if k in ('id','total_nll','mean_nll','scored_tokens','full_logits_sha256','seconds')}
  r['ppl']=math.exp(x['mean_nll'])
  return r
 summary={'rc':code,'seconds':time.monotonic()-started,'overall':metrics(q['overall']),'streams':[metrics(x) for x in q['streams']],'forward_rows':q.get('forward_rows')}
 write(O/f'{tag}.metrics.json',summary)
 result['runs'][tag]=summary
 write(O/'result.json',result)
 return q

def compare(a,b,tag,observation=False):
 aa={p.relative_to(O/a).as_posix():p for p in (O/a).rglob('*.scores.bin')}
 bb={p.relative_to(O/b).as_posix():p for p in (O/b).rglob('*.scores.bin')}
 pairs=[]
 for name in sorted(aa.keys() & bb.keys()):
  cmp=call(['cmp',str(aa[name]),str(bb[name])])
  pairs.append({'file':name,'cmp_rc':cmp.returncode,'a_sha256':sha(aa[name]),'b_sha256':sha(bb[name])})
 qa=load(O/a/'manifest.json');qb=load(O/b/'manifest.json')
 sa={x['id']:x for x in qa['streams']};sb={x['id']:x for x in qb['streams']}
 if sa.keys()!=sb.keys(): raise RuntimeError('stream sets differ')
 for name,q in [(a,sa),(b,sb)]:
  write(O/f'{name}.logits-hashes.json',{k:x['full_logits_sha256'] for k,x in sorted(q.items())})
 hash_cmp=call(['cmp',str(O/f'{a}.logits-hashes.json'),str(O/f'{b}.logits-hashes.json')]).returncode
 deltas={k:abs(sa[k]['mean_nll']-sb[k]['mean_nll']) for k in sa}
 overall_delta=abs(qa['overall']['mean_nll']-qb['overall']['mean_nll'])
 mean_equal=all(x==0 for x in deltas.values()) and overall_delta==0
 score_equal=bool(pairs) and aa.keys()==bb.keys() and all(p['cmp_rc']==0 for p in pairs)
 eq=score_equal and hash_cmp==0 and mean_equal
 evidence={'bit_identical':eq,'scores_bit_identical':score_equal,'logits_hash_cmp_rc':hash_cmp,'mean_nll_equal':mean_equal,'scores_file_sets_equal':aa.keys()==bb.keys(),'score_pairs':pairs,'max_abs_delta_mean_nll':max([overall_delta,*deltas.values()]),'overall_abs_delta_mean_nll':overall_delta,'stream_abs_delta_mean_nll':deltas}
 if observation: evidence['kind']='observation'
 else: evidence['verdict']='PASS' if eq else 'FAIL'
 write(O/f'{tag}.comparison.json',evidence)
 return evidence

try:
 if int((U/'build.rc').read_text())!=0 or int((U/'tests/tests.rc').read_text())!=0: raise RuntimeError('build/tests not passing')
 log=(U/'tests/long_window_chunks_cover_every_scored_position_once.log').read_text()
 if 'long_window_chunks_cover_every_scored_position_once ... ok' not in log: raise RuntimeError('coverage test did not run')
 result['linux_tests']['chunk_coverage']='PASS'
 hashes={f'{role}_{kind}':sha(root/'bundle'/kind) for role,root in [('old',T),('new',U)] for kind in ('xtask','probes.ptx')}
 if hashes['old_xtask']!='acab92e55ffb01ef66c9181a39674bf7c958b56c9bb75784512b650a4e11a8cf': raise RuntimeError('old binary hash mismatch')
 result['hashes']=hashes;result['ptx_hashes_equal']=hashes['old_probes.ptx']==hashes['new_probes.ptx']
 result['streams_sha256']=sha(STREAMS)
 write(O/'result.json',result)
 lock=open('/tmp/mesh-specialize-gpu0.lock','a')
 subprocess.run(['flock','-w','7200',str(lock.fileno())],pass_fds=(lock.fileno(),),check=True)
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
 old=run('old-512',T/'bundle',512,256)
 new=run('new-512',U/'bundle',512,256)
 if old is not None and new is not None:
  result['bit_identity_512']=compare('old-512','new-512','identity-512')
  if not result['bit_identity_512']['bit_identical']: rc=1
 else: rc=2
 for tag,ctx,stride,rows in [('new-4096-2048',4096,2048,2048),('new-8192-2048',8192,4096,2048),('new-4096-512',4096,2048,512),('new-8192-512',8192,4096,512)]:
  q=run(tag,U/'bundle',ctx,stride,rows)
  result[f'long_{ctx}'][str(rows)]=result['runs'][tag]
  if q is None: rc=2
  write(O/'result.json',result)
 for ctx in (4096,8192):
  a=f'new-{ctx}-2048';b=f'new-{ctx}-512'
  if (O/a/'manifest.json').exists() and (O/b/'manifest.json').exists():
   result['chunk_invariance'][str(ctx)]=compare(a,b,f'chunk-invariance-{ctx}',True)
  else: result['chunk_invariance'][str(ctx)]={'kind':'observation','available':False}
 write(O/'result.json',result)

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
