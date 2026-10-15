#!/usr/bin/env bash
set -euo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1
if [[ ${1:-} != --locked ]]; then
 exec flock -w 7200 /tmp/mesh-specialize-gpu0.lock bash "$0" --locked
fi
exec python3 - "$@" <<'PY'
import hashlib, importlib.util, json, os, re, shutil, signal, subprocess, sys, time, traceback
from pathlib import Path
from types import SimpleNamespace
os.environ['PATH']='/usr/local/cuda/bin:/opt/cuda/bin:'+os.environ.get('PATH','/usr/bin:/bin')
V=Path('/home/ndizazzo/dev/mesh/worktrees/item23-score-b-20261014.8CfYnT')
O=V/'loads-first-b'
EXPECTED=['16dc5aad3df36bb8e37965ea1e24f9cc4e975622010e91690f85a0f0a489c918','f1b02ffbf069f8e6696f0c32bad4cd5e8a426f88027c0f2df8fded0e78646330']
MODEL=Path('/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer')
MODEL_EXPECTED='74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82'
FILTER='regex=loads_first'
FLAGS={'SWIGLU':'MESH_SPECIALIZE_NVFP4_SWIGLU_CODEGEN','PAIR':'MESH_SPECIALIZE_FP8_PAIR_CODEGEN'}
ARMS={'SWIGLU':{FLAGS['SWIGLU']:'loads-first'},'PAIR':{FLAGS['PAIR']:'loads-first'},'BOTH':{f:'loads-first' for f in FLAGS.values()}}
SYMBOLS={'GDN':'fp8_a16_gdn_conv_decode_ninfer_silu_loads_first','PAIR':'fp8_a16_decode_pair_loads_first','SWIGLU':'nvfp4_swiglu_a16_act_ninfer_silu_loads_first'}
run_durations=[]; drops=[]; arm_results={}; active_started=time.monotonic()
UNITS=['ninfer-qwen38.service','battlecity-comfy.service']
def load(p): return json.loads(Path(p).read_text())
def write(p,q): Path(p).write_text(json.dumps(q,indent=2,allow_nan=False)+'\n')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''): h.update(b)
 return h.hexdigest()
def call(args): return subprocess.run(args,capture_output=True,text=True)
def module(name,p):
 spec=importlib.util.spec_from_file_location(name,p); m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def extract(stats,dest,raw,receipt,side,cfg,n,rep,order,pos,ptx_hash,capacity):
 args=SimpleNamespace(cell=f'{cfg},in={n}',input_tokens=n,rep=rep,kv=cfg.split('-')[1],mode='off' if cfg.split('-')[0]=='mtp0' else cfg.split('-')[0],order=order,position=pos,env=json.dumps(receipt['environment']),report=str(raw),rc=receipt['rc'],kind='model',unsupported=None,expect_kv=cfg.split('-')[1],expect_capacity=capacity,mem_log=None,out=str(dest))
 try:
  stats.cmd_sample_ours(args); sample=load(dest)
  if sample['status']=='ok':
   q=load(raw)
   if q.get('ptx_sha256')!=ptx_hash: sample['reasons'].append('PTX hash mismatch')
   if q.get('speculation_mode')!=args.mode: sample['reasons'].append('speculation mode mismatch')
   sample['valid']=not sample['reasons']
 except Exception as e:
  sample=stats.base_sample(args,side,args.cell,n);sample['reasons']=[f'extractor failed: {e}']
 sample['mode']=cfg.split('-')[0]
 sample['side']=side;sample['role']='OFF baseline' if side=='ninfer' else 'ON candidate'
 sample['source']={'report':str(raw),'rc':receipt['rc']}
 dest.write_text(json.dumps(sample)+'\n');return sample
if O.exists() or O.is_symlink():
 print('ABORT: output already exists',flush=True);sys.exit(2)
O.mkdir()
initial={};child=None;scopes=[];locked=False;lock=None;rc=0;started=time.strftime('%Y-%m-%d %H:%M:%S');manifest={}
def stop_child():
 global child
 if child is None: return True
 try: os.killpg(child.pid,signal.SIGTERM)
 except ProcessLookupError: pass
 try: child.wait(timeout=30)
 except subprocess.TimeoutExpired:
  os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=30)
 child=None;return True
def interrupted(sig,frame): raise SystemExit(128+sig)
for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP): signal.signal(sig,interrupted)
def run(tag,role,mode,kv,n,outputs=256,capacity=40960,graph='auto',tool=None):
 global child
 env={k:v for k,v in os.environ.items() if not k.startswith('MESH_SPECIALIZE_')}
 additions={'CUDA_VISIBLE_DEVICES':'0','MESH_SPECIALIZE_SPECULATION':mode,'MESH_SPECIALIZE_KV_DTYPE':kv,'MESH_SPECIALIZE_DECODE_GRAPH':graph,'MESH_SPECIALIZE_VERIFY_GRAPH':graph}
 if role in ARMS: additions.update(ARMS[role])
 additions.pop('MESH_SPECIALIZE_VERIFY_GRAPH')
 if graph=='auto': additions.pop('MESH_SPECIALIZE_DECODE_GRAPH')
 env.update(additions)
 tokens=O/'inputs'/f'{n}.txt';raw=O/'raw'/f'{tag}.json';log=O/'raw'/f'{tag}.log'
 cmd=[str(V/'bundle/xtask'),'specialize','qwen-model-bench','--artifact',str(MODEL),'--tokens','@'+str(tokens),'--output-tokens',str(outputs),'--repetitions','1','--ptx',str(V/'bundle/probes.ptx'),'--device','0','--output',str(raw),'--capacity',str(capacity)]
 scope=None;memory={};preflight=None
 if tool:
  deadline=time.monotonic()+600
  while True:
   available=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024
   if available>=50*1024**3 or time.monotonic()>=deadline: break
   time.sleep(10)
  mem={k:int(v.split()[0])*1024 for k,v in (l.split(':',1) for l in Path('/proc/meminfo').read_text().splitlines())}
  used=mem['SwapTotal']-mem['SwapFree'];preflight={'required_bytes':50*1024**3,'mem_available_bytes':mem['MemAvailable'],'swap_used_bytes':used,'swap_total_bytes':mem['SwapTotal'],'pass':mem['MemAvailable']>=50*1024**3 and (used<mem['SwapTotal']/2 if mem['SwapTotal'] else used==0)}
  write(O/f'{tag}.memory-preflight.json',preflight)
  if not preflight['pass']:
   write(O/f'{tag}.qualification.json',{'status':'UNQUALIFIED','rc':None,'summary':None,'filter':FILTER,'oom':False,'reason':'memory preflight failed'});return None
  scope=f'loads-first-b-{tag}-{os.getpid()}.scope';scopes.append(scope)
  san=['compute-sanitizer','--tool',tool,'--error-exitcode','97']
  san+=['--kernel-name',FILTER]
  cmd=['systemd-run','--user','--scope','--unit='+scope,'-p','MemoryMax=48G','-p','MemorySwapMax=16G','-p','ManagedOOMPreference=omit','timeout','--kill-after=30s','5400',*san,*cmd]
 else: cmd=['timeout','--foreground','--kill-after=30s','1800',*cmd]
 run_started=time.monotonic()
 print('RUN',tag,time.strftime('%FT%T'),flush=True)
 with log.open('w') as f:
  child=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=env,start_new_session=True)
  while child.poll() is None:
   if scope:
    cg=call(['systemctl','--user','show',scope,'-p','ControlGroup','--value']).stdout.strip()
    if cg:
     for key in ('memory.peak','memory.swap.peak','memory.events'):
      try: memory[key]=(Path('/sys/fs/cgroup'+cg)/key).read_text().strip()
      except OSError: pass
     write(O/f'{tag}.memory.json',memory)
   time.sleep(2)
  code=child.returncode
  if code<0: code=128-code
  stop_child()
 receipt={'rc':code,'revision':'same-binary-loads-first','xtask_sha256':EXPECTED[0],'ptx_sha256':EXPECTED[1],'tokens_sha256':sha(tokens),'kv':kv,'mode':mode,'environment':[f'{k}={v}' for k,v in additions.items()],'argv':cmd}
 write(O/f'{tag}.run.json',receipt)
 if tool:
  journal=call(['journalctl','--user','-u',scope,'--since',started,'--no-pager']).stdout;(O/f'{tag}.scope-journal.log').write_text(journal)
  properties=call(['systemctl','--user','show',scope,'-p','Result','-p','MemoryPeak','-p','MemorySwapPeak']).stdout;(O/f'{tag}.scope.txt').write_text(properties)
  text=log.read_text();lines=[l for l in text.splitlines() if ('ERROR SUMMARY:' if tool=='synccheck' else 'RACECHECK SUMMARY:') in l]
  summary=lines[-1] if lines else None
  events=dict(l.split() for l in memory.get('memory.events','').splitlines())
  oom=code in (137,143) or bool(re.search(r'oom-kill|\bOOM\b',journal+'\n'+properties,re.I)) or int(events.get('oom_kill',0))>0
  good=bool(summary and ('ERROR SUMMARY: 0 errors' if tool=='synccheck' else 'RACECHECK SUMMARY: 0 hazards displayed') in summary)
  valid=False
  try:
   q=load(raw);valid=bool(q) and q.get('completed') is True and q.get('configured_capacity')==capacity and q.get('speculation_mode')=='off' and len(q['repetitions'][0]['generated_token_ids'])==outputs
  except Exception: pass
  names=sorted(set(re.findall(r'(?:in|kernel)\s+(?:kernel\s+)?["\']?([\w]+)',text)) & set(manifest['racecheck_filter_matching_ptx_entries']))
  qual={'status':'UNQUALIFIED' if oom or (code!=0 and good) else 'PASS' if code==0 and good and valid else 'FAIL','rc':code,'summary':summary,'filter':FILTER,'oom':oom,'bench_valid':valid,'scope':scope,'memory':memory,'instrumented_kernel_names_observed':names,'log_tail':text.splitlines()[-20:] if code else []}
  write(O/f'{tag}.qualification.json',qual)
  manifest.setdefault('sanitizer_runs',{})[tag]=qual;write(O/'manifest.json',manifest)
  call(['systemctl','--user','stop',scope])
 run_durations.append(time.monotonic()-run_started)
 print('DONE',tag,'rc='+str(code),flush=True);return receipt
try:
 (O/'raw').mkdir();(O/'inputs').mkdir()
 actual=[sha(V/'bundle/xtask'),sha(V/'bundle/probes.ptx'),sha(MODEL)];write(O/'hash-preflight.json',{'expected':EXPECTED+[MODEL_EXPECTED],'actual':actual})
 if actual!=EXPECTED+[MODEL_EXPECTED]: raise RuntimeError('ABORT: xtask/PTX hash mismatch')
 locked=True # outer flock -w 7200 owns GPU0 throughout cleanup
 for unit in UNITS:
  state=call(['systemctl','--user','is-active',unit]);initial[unit]=state.stdout.strip()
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
 shutil.copytree(V/'loads-first-a/tools',O/'tools')
 input_sources={}
 for n in (512,2048,8192,32767):
  source=V/'decode-budget-a/inputs'/f'{n}.txt'
  shutil.copy2(source,O/'inputs'/f'{n}.txt')
  ids=[int(x) for x in source.read_text().strip().split(',')]
  if len(ids)!=n: raise RuntimeError('wrong input token count')
  input_sources[str(n)]={'path':str(source),'sha256':sha(source)}
 ids=[int(x) for x in (O/'inputs/512.txt').read_text().strip().split(',')][:128]
 (O/'inputs/128.txt').write_text(','.join(map(str,ids))+'\n')
 manifest={'arms':{'OFF':{},**ARMS},'sample_side_mapping':{'ninfer':'OFF','ours':'BOTH'},'hashes':dict(zip(['xtask','ptx','model'],actual)),'input_sources':input_sources,'promotion':False,'sanitizers':'SKIPPED: passed in loads-first-a','output_tokens':256,'capacity':40960,'gpu':0,'drops':drops,'decisions':['Copy run-a runner and exact run-a tools, not a separate harness','No rebuild, git, local repo edits or earlier receipt mutations','All arms share sanitized environment and argv except candidate flags','Runtime selector mtp0=off, mtp1=mtp1, mtp4=mtp4; sample mode retains mtpN for gate','Defaults remain unset','AB/BA alternating seven matched pairs','Drop mtp4-bf16@8192 first only if total runtime projection exceeds 10800 seconds']}
 write(O/'manifest.json',manifest)
 sys.path.insert(0,str(O/'tools'));import stats
 active_started=time.monotonic()
 for arm in ARMS:
  (O/arm).mkdir()
 def divergence(a,b):
  return next((i for i in range(max(len(a),len(b))) if i>=len(a) or i>=len(b) or a[i]!=b[i]),None)
 def report_or_empty(tag):
  try: return load(O/'raw'/f'{tag}.json')
  except (OSError,ValueError): return {}
 identity_specs=[(f'{mode}-{kv}@512',mode,kv,512) for mode in ('mtp1','mtp4') for kv in ('bf16','fp8')]+[(f'mtp0-{kv}@32767','off',kv,32767) for kv in ('bf16','fp8')]
 identity={arm:[] for arm in ARMS}
 calibration={}
 for case,mode,kv,n in identity_specs:
  tag=f'identity-{case}-OFF';receipt=run(tag,'OFF',mode,kv,n)
  calibration[(mode,kv,n)]=run_durations[-1]
  off_receipt,off=receipt,report_or_empty(tag)
  for arm in ARMS:
   tag=f'identity-{case}-{arm}';receipt=run(tag,arm,mode,kv,n)
   calibration[(mode,kv,n)]=max(calibration[(mode,kv,n)],run_durations[-1])
   arrays={};prompts={};errors=[]
   for role,r,q in [('OFF',off_receipt,off),(arm,receipt,report_or_empty(tag))]:
    try:
     arrays[role]=q['repetitions'][0]['generated_token_ids'];prompts[role]=q['prompt_token_ids']
     expected=[int(x) for x in (O/'inputs'/f'{n}.txt').read_text().strip().split(',')]
     if r['rc']!=0 or q.get('completed') is not True or q.get('configured_capacity')!=40960 or q.get('speculation_mode')!=mode or q.get('ptx_sha256')!=EXPECTED[1] or q.get('model_source',{}).get('source_sha256')!=MODEL_EXPECTED or len(arrays[role])!=256 or prompts[role]!=expected or q['execution']['stream_forward'].get('kv_dtype')!=kv: errors.append(role+': invalid bench report')
    except Exception as e: errors.append(role+': '+str(e))
   first=divergence(arrays.get('OFF',[]),arrays.get(arm,[]));prompt_first=divergence(prompts.get('OFF',[]),prompts.get(arm,[]))
   equal=len(arrays)==2 and first is None and len(prompts)==2 and prompt_first is None
   identity[arm].append({'case':case,'identical':equal,'prompt_first_divergence_index':prompt_first,'first_divergence_index':first,'failures':errors,'status':'FAIL' if errors else 'PASS' if equal else 'DIVERGENT','off_source':str(O/'raw'/f'identity-{case}-OFF.json'),'on_source':str(O/'raw'/f'{tag}.json')})
   write(O/arm/'identity.json',{'cases':identity[arm],'status':'PASS' if len(identity[arm])==6 and all(c['status']=='PASS' for c in identity[arm]) else 'FAIL' if any(c['failures'] for c in identity[arm]) else 'DIVERGENT'})
 specs=[('mtp1-bf16',512),('mtp4-bf16',512),('mtp4-bf16',8192),('mtp0-bf16',32767),('mtp0-fp8',512)]
 def estimate(cfg,n):
  mode,kv=cfg.split('-');mode='off' if mode=='mtp0' else mode
  if (mode,kv,n) in calibration: return calibration[(mode,kv,n)]
  if n==8192: return calibration[(mode,kv,512)]+8
  return calibration[(mode,kv,32767)]
 projected=(time.monotonic()-active_started)+14*sum(estimate(cfg,n) for cfg,n in specs)
 if projected>10800:
  drops.append({'cell':'mtp4-bf16,in=8192','reason':'projected total exceeds 3 hours','projected_seconds':projected})
  specs.remove(('mtp4-bf16',8192))
 manifest['projected_seconds_before_drop']=projected;manifest['projected_seconds_after_drop']=(time.monotonic()-active_started)+14*sum(estimate(cfg,n) for cfg,n in specs);manifest['drops']=drops
 manifest['timing_cells']=[f'{cfg},in={n}' for cfg,n in specs]
 write(O/'manifest.json',manifest);write(O/'budget.json',{'projected_seconds':projected,'drops':drops,'calibration_seconds':{str(k):t for k,t in calibration.items()}})
 a=O/'BOTH';cells=manifest['timing_cells'];(a/'cells.txt').write_text('\n'.join(cells)+'\n');(a/'samples.jsonl').write_text('')
 for rep in range(1,8):
  order='AB' if rep%2 else 'BA';roles=['OFF','BOTH'] if rep%2 else ['BOTH','OFF']
  for cell in cells if rep%2 else list(reversed(cells)):
   cfg,n=cell.split(',in=');n=int(n);mode,kv=cfg.split('-');mode='off' if mode=='mtp0' else mode
   for pos,role in enumerate(roles):
    tag=f'BOTH-{cfg}-in{n}-rep{rep}-{role}';receipt=run(tag,role,mode,kv,n)
    sample=extract(stats,a/f'{tag}.sample.jsonl',O/'raw'/f'{tag}.json',receipt,'ninfer' if role=='OFF' else 'ours',cfg,n,rep,order,pos,EXPECTED[1],40960)
    stats.append_jsonl(str(a/'samples.jsonl'),[sample])
  print(f'BOTH REP {rep}/7 complete',flush=True)
 for kind,args in [('report',[sys.executable,str(O/'tools/stats.py'),'report','--jsonl',str(a/'samples.jsonl'),'--expect-cells',str(a/'cells.txt'),'--out-md',str(a/'report.md'),'--out-json',str(a/'report.json')]),('gate',[sys.executable,str(O/'tools/report_gate.py'),'--report',str(a/'report.json'),'--samples',str(a/'samples.jsonl'),'--expect-cells',str(a/'cells.txt'),'--required-pairs','7','--out',str(a/'gate.json')])]:
  proc=call(args);(a/f'{kind}.log').write_text(proc.stdout+proc.stderr);write(a/f'{kind}-exit.json',proc.returncode)
except SystemExit as e: rc=int(e.code or 0)
except BaseException as e:
 rc=2;write(O/'runner-error.json',{'error':repr(e),'traceback':traceback.format_exc()});print('RUNNER_ERROR',traceback.format_exc(),flush=True)
finally:
 for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP): signal.signal(sig,signal.SIG_IGN)
 stopped=True
 try:
  for scope in scopes: call(['systemctl','--user','stop',scope])
  stopped=stop_child()
 except Exception: stopped=False
 restored=stopped;health=0
 if locked and stopped:
  for unit,state in initial.items():
   if state=='active' and call(['systemctl','--user','start',unit]).returncode!=0: restored=False
  for attempt in range(120 if initial.get(UNITS[0])=='active' else 1):
   response=call(['curl','-s','-o','/dev/null','-w','%{http_code}','--max-time','2','http://127.0.0.1:1235/health'])
   try: health=int(response.stdout)
   except ValueError: health=0
   if health==200: break
   time.sleep(1)
  if health!=200: restored=False
 after={unit:call(['systemctl','--user','is-active',unit]).stdout.strip() for unit in UNITS}
 if initial and initial!=after: restored=False
 write(O/'cleanup.json',{'restored':restored,'owned_processes_stopped':stopped,'services_before':initial,'services_after':after,'health_http':health})
 def optional(name):
  try: return load(O/name)
  except (OSError,ValueError): return None
 result={'arms':{},'promotion':False,'drops':drops,'timing':[],'cleanup':optional('cleanup.json'),'sanitizers':'SKIPPED: passed in run a'}
 for arm in ARMS: result['arms'][arm]=optional(arm+'/identity.json') or {'status':'INCOMPLETE','cases':[]}
 gate=optional('BOTH/gate.json') or {};report=optional('BOTH/report.json') or {}
 try: samples=[json.loads(l) for l in (O/'BOTH/samples.jsonl').read_text().splitlines()]
 except (OSError,ValueError): samples=[]
 result['sample_counts']={'total':len(samples),'valid':sum(s.get('valid') is True for s in samples),'invalid':sum(s.get('valid') is not True for s in samples)}
 for cell in manifest.get('timing_cells',[]):
  r=next((r for r in report.get('cells',[]) if r['cell']==cell),{});g=next((g for g in gate.get('cells',[]) if g['cell']==cell),{})
  rows=[s for s in samples if s['cell']==cell]
  entry={'cell':cell,'verdict':g.get('verdict','INCOMPLETE'),'gate':g,'pairs':r.get('pairs',0),'valid':sum(s.get('valid') is True for s in rows),'invalid':sum(s.get('valid') is not True for s in rows),'metrics':{m['metric']:m for m in r.get('metrics',[]) if m['metric'] in ('decode_tok_s','full_request_ms')}}
  result['timing'].append(entry)
 result['gate_verdict']=gate.get('verdict','INCOMPLETE');result['gate_complete']=gate.get('complete',False)
 write(O/'result.json',result)
 if not restored: rc=99
 if rc==0 and (any(q['status']!='PASS' for q in result['arms'].values()) or not gate.get('complete') or gate.get('verdict') not in ('PASS','parity') or optional('BOTH/report-exit.json')!=0 or optional('BOTH/gate-exit.json')!=0): rc=1
 write(O/'task-exit.json',{'exit_code':rc,'rc':rc,'restored':restored,'started':started,'finished':time.strftime('%FT%T')})
 print('EXIT='+str(rc),flush=True)
sys.exit(rc)
PY
