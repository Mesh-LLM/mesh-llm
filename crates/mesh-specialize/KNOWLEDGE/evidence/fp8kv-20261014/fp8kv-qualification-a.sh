#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
export PATH="/usr/local/cuda/bin:/opt/cuda/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1
exec python3 - <<'PY'
import hashlib, json, os, shutil, signal, statistics, subprocess, sys, time, traceback
from pathlib import Path
from types import SimpleNamespace
V=Path('/home/ndizazzo/dev/mesh/worktrees/item23-score-b-20261014.8CfYnT')
O=V/'fp8kv-a'
MODEL=Path('/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer')
EXPECTED=['16dc5aad3df36bb8e37965ea1e24f9cc4e975622010e91690f85a0f0a489c918','f1b02ffbf069f8e6696f0c32bad4cd5e8a426f88027c0f2df8fded0e78646330','74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82']
UNITS=['ninfer-qwen38.service','battlecity-comfy.service']
resume=os.environ.get('FP8KV_RESUME_MTP0')=='1'
if O.exists() and not resume:
 print('ABORT output already exists\nEXIT=2',flush=True);sys.exit(2)
O.mkdir(exist_ok=resume)
def write(p,q): Path(p).write_text(json.dumps(q,indent=2,allow_nan=False)+'\n')
def load(p): return json.loads(Path(p).read_text())
def call(a): return subprocess.run(a,capture_output=True,text=True)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
 return h.hexdigest()
initial={};child=None;locked=False;lock=None;rc=0;started=time.time();memory=[];divergence=[];samples=[]
if resume:
 memory=load(O/'memory.json')['samples'];divergence=[x for x in load(O/'divergence.json') if not x['cell'].startswith('mtp0-')]
evidence={'score_fp8':'NOT-SUPPORTED','scope':'Requested legacy scoring path with only KV dtype, forward rows and logits hash set','citations':[
 'src/crates/mesh-specialize/src/kernels/cuda/resident_model_score.rs:166 reads MESH_SPECIALIZE_EXECUTION',
 'src/crates/mesh-specialize/src/kernels/cuda/resident_model_score.rs:630-634 unset execution selects legacy; stream requires explicit opt-in',
 'src/crates/mesh-specialize/src/kernels/cuda/resident_model_score.rs:453-454 legacy prefill calls forward_window',
 'src/crates/mesh-specialize/src/kernels/cuda/resident_model_score.rs:343-359 forward_window calls Model.forward_hidden',
 'src/crates/mesh-specialize/src/kernels/cuda/resident_model.rs:454 legacy forward calls ensure_bf16',
 'src/crates/mesh-specialize/src/kernels/kv_dtype.rs:136-143 ensure_bf16 rejects fp8'],
 'alternative':'Explicit MESH_SPECIALIZE_EXECUTION=stream exists, but is outside the requested template conditions; no substitution made',
 'dtype_fields':{'run_receipt':'kv and environment.MESH_SPECIALIZE_KV_DTYPE','bench':'execution.stream_forward.kv_dtype','opt_in_stream_score':'stream_forward.kv_dtype','legacy_score':'No kv dtype field; stream_forward is null'}}
result={'item':20,'quality_4096':{'status':'NOT-SUPPORTED'},'quality_8192':{'status':'NOT-SUPPORTED'},'score_fp8':'NOT-SUPPORTED','gate':{'verdict':'INCOMPLETE'},'memory':{'kind':'sampled used device memory, NOT a peak','samples':memory},'promotion':False}
def interrupted(sig,frame): raise SystemExit(128+sig)
for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP): signal.signal(sig,interrupted)
def stop_child():
 global child
 if child is not None:
  if child.poll() is None:
   try: os.killpg(child.pid,signal.SIGTERM)
   except ProcessLookupError: pass
   try: child.wait(timeout=30)
   except subprocess.TimeoutExpired:
    os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=30)
  child=None
def run(tag,kv,mode,n):
 global child
 env={k:v for k,v in os.environ.items() if not k.startswith('MESH_SPECIALIZE_')}
 additions={'CUDA_VISIBLE_DEVICES':'0','MESH_SPECIALIZE_SPECULATION':'off' if mode=='mtp0' else mode,'MESH_SPECIALIZE_KV_DTYPE':kv}
 env.update(additions)
 raw=O/'raw'/f'{tag}.json';tokens=O/'inputs'/f'{n}.txt'
 cmd=['timeout','--foreground','--kill-after=30s','1800',str(V/'bundle/xtask'),'specialize','qwen-model-bench','--artifact',str(MODEL),'--tokens','@'+str(tokens),'--output-tokens','256','--repetitions','1','--ptx',str(V/'bundle/probes.ptx'),'--device','0','--output',str(raw),'--capacity','40960']
 print('RUN',tag,time.strftime('%FT%T'),flush=True);t=time.monotonic();observations=[]
 with (O/'raw'/f'{tag}.log').open('w') as f:
  child=subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
  while child.poll() is None:
   p=call(['nvidia-smi','-i','0','--query-gpu=memory.used','--format=csv,noheader,nounits'])
   try: observations.append({'elapsed_seconds':time.monotonic()-t,'used_mib':float(p.stdout.strip())})
   except ValueError: pass
   time.sleep(1)
  code=child.returncode
 stop_child()
 if code<0: code=128-code
 receipt={'rc':code,'seconds':time.monotonic()-t,'kv':kv,'mode':mode,'environment':additions,'argv':cmd,'xtask_sha256':EXPECTED[0],'ptx_sha256':EXPECTED[1],'model_sha256':EXPECTED[2],'tokens_sha256':sha(tokens)}
 write(O/f'{tag}.run.json',receipt)
 m={'tag':tag,'kv':kv,'mode':mode,'input_tokens':n,'kind':'nvidia-smi sampled used memory, NOT a peak','sample_count':len(observations),'maximum_observed_mib':max((x['used_mib'] for x in observations),default=None),'observations':observations}
 try:
  q=load(raw);m['bench_memory']=q.get('memory');m['allocation_bytes']=q.get('allocation_bytes')
 except (OSError,ValueError): pass
 write(O/f'{tag}.memory.json',m);memory.append(m);write(O/'memory.json',result['memory'])
 print('DONE',tag,'rc='+str(code),'seconds='+str(receipt['seconds']),flush=True)
 return receipt
def extract(tag,receipt,side,mode,n,rep,order,pos):
 raw=O/'raw'/f'{tag}.json';dest=O/f'{tag}.sample.jsonl'
 # The unmodified gate requires one profile label for both arms. kv=fp8 is
 # the candidate cell label; actual dtype remains in info and the run receipt.
 args=SimpleNamespace(cell=f'{mode}-fp8,in={n}',input_tokens=n,rep=rep,kv='fp8',mode=mode,order=order,position=pos,env=json.dumps(receipt['environment']),report=str(raw),rc=receipt['rc'],kind='model',unsupported=None,expect_kv=receipt['kv'],expect_capacity=40960,mem_log=None,out=str(dest))
 try:
  stats.cmd_sample_ours(args);sample=load(dest)
  if sample['status']=='ok':
   q=load(raw)
   if q.get('ptx_sha256')!=EXPECTED[1]: sample['reasons'].append('PTX hash mismatch')
   if q.get('speculation_mode')!=('off' if mode=='mtp0' else mode): sample['reasons'].append('speculation mode mismatch')
   if sample['info'].get('kv_dtype')!=receipt['kv']: sample['reasons'].append('missing or wrong actual KV dtype')
   if q.get('prompt_token_ids')!=[int(x) for x in (O/'inputs'/f'{n}.txt').read_text().strip().split(',')]: sample['reasons'].append('prompt identity mismatch')
   sample['valid']=not sample['reasons']
 except Exception as e:
  sample=stats.base_sample(args,side,args.cell,n);sample['reasons']=[f'extractor failed: {e}']
 sample['side']=side;sample['role']='bf16 baseline' if side=='ninfer' else 'fp8 candidate';sample['actual_kv_dtype']=receipt['kv'];sample['source']={'report':str(raw),'rc':receipt['rc']}
 dest.write_text(json.dumps(sample)+'\n');stats.append_jsonl(str(O/'samples.jsonl'),[sample]);samples.append(sample)
 return sample
try:
 write(O/'result.json',result);write(O/'step0.json',evidence)
 for d in ('raw','inputs'): (O/d).mkdir(exist_ok=resume)
 actual=[sha(V/'bundle/xtask'),sha(V/'bundle/probes.ptx'),sha(MODEL)]
 write(O/'hash-preflight.json',{'expected':EXPECTED,'actual':actual,'matched':actual==EXPECTED})
 if actual!=EXPECTED: raise RuntimeError('ABORT: required hash mismatch')
 if not resume: shutil.copytree(V/'fp8-verify-v2-a/tools',O/'tools')
 write(O/'tool-hashes.json',{p.name:sha(p) for p in (O/'tools').iterdir() if p.is_file()})
 sys.path.insert(0,str(O/'tools'));import stats
 prompts_path=Path('/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927/matched-prompts.json')
 prompts=load(prompts_path)['prompts']
 for name,n in [('pg19-512',512),('pg19-8k',8192),('wiki-32k',32767)]:
  tokens=next(x['tokens'] for x in prompts if x['name']==name)
  if len(tokens)!=n: raise RuntimeError('wrong prompt length')
  (O/'inputs'/f'{n}.txt').write_text(','.join(map(str,tokens))+'\n')
 cells=[f'{mode}-fp8,in={n}' for mode in ('mtp0','mtp1','mtp4') for n in (512,8192,32767)]
 manifest={'item':20,'arms':{'ninfer':'bf16','ours':'fp8'},'cell_kv_label':'candidate profile, actual arm dtype in info.kv_dtype and actual_kv_dtype','capacity':40960,'output_tokens':256,'required_pairs':7,'all_other_MESH_SPECIALIZE_unset':True,'promotion':False,'dropped_cells':[],'input_source':str(prompts_path),'inputs_sha256':{str(n):sha(O/'inputs'/f'{n}.txt') for n in (512,8192,32767)}}
 if resume:
  manifest=load(O/'manifest.json');manifest['mtp0_selector_correction']='mtp0 cell uses MESH_SPECIALIZE_SPECULATION=off; initial rejected attempts preserved in rejected-mtp0'
  archive=O/'rejected-mtp0';archive.mkdir()
  for p in list(O.glob('mtp0-*'))+list((O/'raw').glob('mtp0-*')):
   shutil.move(str(p),str(archive/p.name))
  previous=[json.loads(l) for l in (O/'samples.jsonl').read_text().splitlines()]
  (archive/'samples.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in previous if x['cell'].startswith('mtp0-')))
  samples=[x for x in previous if not x['cell'].startswith('mtp0-')]
  (O/'samples.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in samples))
  memory[:]=[x for x in memory if x['mode']!='mtp0']
 else: (O/'samples.jsonl').write_text('')
 write(O/'manifest.json',manifest)
 lock=open('/tmp/mesh-specialize-gpu0.lock','a');print('WAIT flock -w 7200',flush=True)
 subprocess.run(['flock','-w','7200',str(lock.fileno())],pass_fds=(lock.fileno(),),check=True);locked=True
 for unit in UNITS:
  initial[unit]=call(['systemctl','--user','is-active',unit]).stdout.strip()
  if initial[unit] not in ('active','inactive','failed'): raise RuntimeError('unrecognized service state')
 write(O/'services-before.json',initial)
 for unit,state in initial.items():
  if state=='active': subprocess.run(['systemctl','--user','stop',unit],check=True)
 for attempt in range(30):
  apps=call(['nvidia-smi','-i','0','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader']);(O/'gpu0-exclusive.csv').write_text(apps.stdout)
  if apps.returncode==0 and not apps.stdout.strip(): break
  time.sleep(1)
 else: raise RuntimeError('GPU0 not exclusive')
 bench_start=time.monotonic()
 for rep in range(1,8):
  order='AB' if rep%2 else 'BA';roles=[('ninfer','bf16'),('ours','fp8')] if rep%2 else [('ours','fp8'),('ninfer','bf16')]
  run_cells=[x for x in cells if not resume or x.startswith('mtp0-')]
  for cell in run_cells if rep%2 else list(reversed(run_cells)):
   cfg,n=cell.split(',in=');mode=cfg.split('-')[0];n=int(n);arrays={}
   for pos,(side,kv) in enumerate(roles):
    tag=f'{mode}-in{n}-rep{rep}-{kv}';receipt=run(tag,kv,mode,n);sample=extract(tag,receipt,side,mode,n,rep,order,pos)
    if sample['valid']: arrays[side]=load(O/'raw'/f'{tag}.json')['repetitions'][0]['generated_token_ids']
   first=next((i for i,(a,b) in enumerate(zip(arrays.get('ninfer',[]),arrays.get('ours',[]))) if a!=b),None)
   divergence.append({'cell':cell,'rep':rep,'first_divergence_index':first,'index_base':0,'compared':min((len(x) for x in arrays.values()),default=0) if len(arrays)==2 else 0,'status':'UNAVAILABLE' if len(arrays)!=2 else 'DIVERGENT' if first is not None else 'IDENTICAL','identity_required':False})
   write(O/'divergence.json',divergence)
  print(f'REP {rep}/7 complete',flush=True)
  if rep==1 and not resume:
   projected=(time.monotonic()-bench_start)*7
   manifest['projected_seconds_from_first_pair_round']=projected
   if projected>3.5*3600:
    dropped='mtp1-fp8,in=32767';cells.remove(dropped);manifest['dropped_cells']=[{'cell':dropped,'reason':'projected runtime exceeds 3.5 h; dropped first as requested','first_pair_retained_in':'excluded-samples.jsonl'}]
    excluded=[x for x in samples if x['cell']==dropped];(O/'excluded-samples.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in excluded));samples[:]=[x for x in samples if x['cell']!=dropped];(O/'samples.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in samples))
   write(O/'manifest.json',manifest)
 (O/'cells.txt').write_text('\n'.join(cells)+'\n')
 for kind,args in [('report',[sys.executable,str(O/'tools/stats.py'),'report','--jsonl',str(O/'samples.jsonl'),'--expect-cells',str(O/'cells.txt'),'--out-md',str(O/'report.md'),'--out-json',str(O/'report.json')]),('gate',[sys.executable,str(O/'tools/report_gate.py'),'--report',str(O/'report.json'),'--samples',str(O/'samples.jsonl'),'--expect-cells',str(O/'cells.txt'),'--required-pairs','7','--out',str(O/'gate.json')])]:
  p=call(args);(O/f'{kind}.log').write_text(p.stdout+p.stderr);write(O/f'{kind}-exit.json',{'rc':p.returncode})
 result['gate']=load(O/'gate.json');result['samples']={'valid':sum(x['valid'] for x in samples),'invalid':sum(not x['valid'] for x in samples),'total':len(samples)}
 if not result['gate']['complete'] or result['gate']['verdict']=='FAIL': rc=1
except SystemExit as e: rc=int(e.code or 0)
except BaseException as e:
 rc=2;write(O/'runner-error.json',{'error':repr(e),'traceback':traceback.format_exc()});print('RUNNER_ERROR',traceback.format_exc(),flush=True)
finally:
 for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP): signal.signal(sig,signal.SIG_IGN)
 stopped=True
 try: stop_child()
 except Exception: stopped=False
 restored=stopped;health=0
 if locked and stopped:
  for unit,state in initial.items():
   if state=='active' and call(['systemctl','--user','start',unit]).returncode!=0: restored=False
  for attempt in range(180):
   p=call(['curl','-s','-o','/dev/null','-w','%{http_code}','--max-time','2','http://127.0.0.1:1235/health'])
   try: health=int(p.stdout)
   except ValueError: health=0
   if health==200: break
   time.sleep(1)
  if health!=200: restored=False
 after={u:call(['systemctl','--user','is-active',u]).stdout.strip() for u in UNITS}
 if initial and initial!=after: restored=False
 cleanup={'restored':restored,'owned_processes_stopped':stopped,'services_before':initial,'services_after':after,'health_http':health,'gpu_lock_acquired':locked,'service_changes_skipped':not locked}
 write(O/'cleanup.json',cleanup);write(O/'memory.json',result['memory']);write(O/'result.json',result)
 if not restored: rc=99
 write(O/'task-exit.json',{'exit_code':rc,'rc':rc,'restored':restored,'started':started,'finished':time.time()})
 print('EXIT='+str(rc),flush=True)
sys.exit(rc)
PY
