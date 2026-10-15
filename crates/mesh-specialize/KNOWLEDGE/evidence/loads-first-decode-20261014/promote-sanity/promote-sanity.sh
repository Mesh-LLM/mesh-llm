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
V=Path('/home/ndizazzo/dev/mesh/worktrees/promote-sanity-20261015.26vcjn')
T=Path('/home/ndizazzo/dev/mesh/worktrees/item23-score-b-20261014.8CfYnT')
O=V/'promote-sanity'
EXPECTED=['7005ef348b52d4c46b0da5018bf3c6051d7590db340cf8d7276a5c36e82bfa1a', 'f1b02ffbf069f8e6696f0c32bad4cd5e8a426f88027c0f2df8fded0e78646330']
MODEL=Path('/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer')
MODEL_EXPECTED='74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82'
FILTER='regex=loads_first'
FLAGS={'SWIGLU':'MESH_SPECIALIZE_NVFP4_SWIGLU_CODEGEN','PAIR':'MESH_SPECIALIZE_FP8_PAIR_CODEGEN'}
ARMS={'DEFAULT':{},'BASELINE':{f:'baseline' for f in FLAGS.values()},'BOGUS':{FLAGS['PAIR']:'bogus'}}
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

selection=[];identity=[];rejection={'status':'FAIL','rc':None};rc=0
try:
 (O/'raw').mkdir();(O/'inputs').mkdir()
 actual=[sha(V/'bundle/xtask'),sha(V/'bundle/probes.ptx'),sha(MODEL)]
 write(O/'hash-preflight.json',{'expected':EXPECTED+[MODEL_EXPECTED],'actual':actual})
 if actual!=EXPECTED+[MODEL_EXPECTED]: raise RuntimeError('bundle/model hash mismatch')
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
 inputs={}
 for n,name in [(512,'pg19-512'),(2048,'wiki-2k')]:
  source=T/'loads-first-b/inputs'/f'{n}.txt';shutil.copy2(source,O/'inputs'/f'{n}.txt')
  if len(source.read_text().strip().split(','))!=n: raise RuntimeError('input size mismatch')
  inputs[name]={'source':str(source),'sha256':sha(source)}
 write(O/'manifest.json',{'staged_tree':'434441accd36f745c514f44ebc76f1ed2b1f3eb9','arms':ARMS,'inputs':inputs,'output_tokens':256,'capacity':40960,'hashes':actual,'selection_source':'bench execution.stream_forward reports, functions.rs:397 and :410; nsys unnecessary if present'})
 for n,name in [(512,'pg19-512'),(2048,'wiki-2k')]:
  for mode in ('off','mtp4'):
   cfg='mtp0-bf16' if mode=='off' else 'mtp4-bf16'
   reports={};errors=[]
   for arm in ('DEFAULT','BASELINE'):
    tag=f'{name}-{cfg}-{arm}'
    r=run(tag,arm,mode,'bf16',n)
    q=load(O/'raw'/f'{tag}.json');reports[arm]=q
    ids=q['repetitions'][0]['generated_token_ids'];expected=[int(x) for x in (O/'inputs'/f'{n}.txt').read_text().strip().split(',')]
    if r['rc']!=0 or q.get('completed') is not True or q.get('configured_capacity')!=40960 or q.get('speculation_mode')!=mode or q.get('ptx_sha256')!=EXPECTED[1] or q.get('model_source',{}).get('source_sha256')!=MODEL_EXPECTED or len(ids)!=256 or q['prompt_token_ids']!=expected or q['execution']['stream_forward'].get('kv_dtype')!='bf16': errors.append(arm+': invalid bench report')
    sf=q['execution']['stream_forward'];sw=sf['nvfp4_swiglu_schedule'];pair=sf['fp8_decode_schedule']
    expected_sw='nvfp4_swiglu_a16_act_ninfer_silu'+('_loads_first' if arm=='DEFAULT' else '')
    expected_pair='fp8_a16_decode_pair'+('_loads_first' if arm=='DEFAULT' else '')
    symbols={'swiglu':sw.get('kernel'),'pair':pair.get('pair_kernel'),'gdn':sf['gdn_fusion_schedule'].get('kernels'),'static_add':sf['fp8_residual_schedule'].get('static_kernels')}
    good=symbols['swiglu']==expected_sw and symbols['pair']==expected_pair and sw.get('a16_handle_resolved') is True and pair.get('pair_handle_resolved') is True and not any('loads_first' in x for x in (symbols['gdn'] or [])+(symbols['static_add'] or []))
    selection.append({'arm':arm,'case':f'{name}/{cfg}','status':'PASS' if good else 'FAIL','symbols':symbols,'file':str(O/'raw'/f'{tag}.json'),'fields':['execution.stream_forward.nvfp4_swiglu_schedule.kernel','execution.stream_forward.fp8_decode_schedule.pair_kernel']})
   def diff(a,b): return next((i for i in range(max(len(a),len(b))) if i>=len(a) or i>=len(b) or a[i]!=b[i]),None)
   a,b=reports['DEFAULT'],reports['BASELINE']
   p=diff(a['prompt_token_ids'],b['prompt_token_ids']);g=diff(a['repetitions'][0]['generated_token_ids'],b['repetitions'][0]['generated_token_ids'])
   identity.append({'case':f'{name}/{cfg}','status':'PASS' if not errors and p is None and g is None else 'FAIL','prompt_first_divergence':p,'generated_first_divergence':g,'prompt_tokens':len(a['prompt_token_ids']),'generated_tokens':len(a['repetitions'][0]['generated_token_ids']),'errors':errors})
   write(O/'identity.json',identity);write(O/'selection.json',selection)
 r=run('unknown-value','BOGUS','off','bf16',512,outputs=1)
 text=(O/'raw/unknown-value.log').read_text()
 message=next((l for l in text.splitlines() if 'MESH_SPECIALIZE_FP8_PAIR_CODEGEN must be baseline or loads-first' in l),None)
 rejection={'status':'PASS' if r['rc']!=0 and message and 'bogus' in message else 'FAIL','rc':r['rc'],'message':message,'file':str(O/'raw/unknown-value.log')}
 write(O/'rejection.json',rejection)
except SystemExit as e: rc=int(e.code or 0)
except BaseException as e:
 rc=2;write(O/'runner-error.json',{'error':repr(e),'traceback':traceback.format_exc()});print(traceback.format_exc(),flush=True)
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

 result={'selection':{'status':'PASS' if len(selection)==8 and all(x['status']=='PASS' for x in selection) else 'FAIL','cases':selection},'rejection':rejection,'identity':{'status':'PASS' if len(identity)==4 and all(x['status']=='PASS' for x in identity) else 'FAIL','cases':identity},'cleanup':load(O/'cleanup.json')}
 result['promotion_sanity']='PASS' if rc==0 and restored and all(result[k]['status']=='PASS' for k in ('selection','rejection','identity')) else 'FAIL'
 write(O/'result.json',result)
 if not restored: rc=99
 if rc==0 and result['promotion_sanity']!='PASS': rc=1
 write(O/'task-exit.json',{'exit_code':rc,'rc':rc,'restored':restored,'started':started,'finished':time.strftime('%FT%T')})
 print('EXIT='+str(rc),flush=True)
sys.exit(rc)
PY
