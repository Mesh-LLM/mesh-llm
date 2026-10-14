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
T=Path('/home/ndizazzo/dev/mesh/worktrees/teacher-build-20261014.l6ojAZ')
R=Path('/home/ndizazzo/dev/mesh/worktrees/residual-operator-build-20261014.okOkiL')
A=Path('/home/ndizazzo/dev/mesh/worktrees/optimization-build-20261013.gx5CMO')
V=Path('/home/ndizazzo/dev/mesh/worktrees/item23-score-b-20261014.8CfYnT')
O=V/'fp8-verify-v2-a'
EXPECTED=['16dc5aad3df36bb8e37965ea1e24f9cc4e975622010e91690f85a0f0a489c918','f1b02ffbf069f8e6696f0c32bad4cd5e8a426f88027c0f2df8fded0e78646330']
MODEL=Path('/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer')
MODEL_EXPECTED='74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82'
FILTER='regex=attention_split_fine_fp8'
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
 args=SimpleNamespace(cell=f'{cfg},in={n}',input_tokens=n,rep=rep,kv='fp8',mode=cfg.split('-')[0],order=order,position=pos,env=json.dumps(receipt['environment']),report=str(raw),rc=receipt['rc'],kind='model',unsupported=None,expect_kv='fp8',expect_capacity=capacity,mem_log=None,out=str(dest))
 try:
  stats.cmd_sample_ours(args); sample=load(dest)
  if sample['status']=='ok':
   q=load(raw)
   if q.get('ptx_sha256')!=ptx_hash: sample['reasons'].append('PTX hash mismatch')
   if q.get('speculation_mode')!=args.mode: sample['reasons'].append('speculation mode mismatch')
   sample['valid']=not sample['reasons']
 except Exception as e:
  sample=stats.base_sample(args,side,args.cell,n);sample['reasons']=[f'extractor failed: {e}']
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
 if role=='on': additions['MESH_SPECIALIZE_KV_FP8_ATTENTION_KERNEL']='v2'
 if not tool:
  additions.pop('MESH_SPECIALIZE_DECODE_GRAPH');additions.pop('MESH_SPECIALIZE_VERIFY_GRAPH')
 env.update(additions)
 tokens=O/'inputs'/f'{n}.txt';raw=O/'raw'/f'{tag}.json';log=O/'raw'/f'{tag}.log'
 cmd=[str(V/'bundle/xtask'),'specialize','qwen-model-bench','--artifact',str(MODEL),'--tokens','@'+str(tokens),'--output-tokens',str(outputs),'--repetitions','1','--ptx',str(V/'bundle/probes.ptx'),'--device','0','--output',str(raw),'--capacity',str(capacity)]
 scope=None;memory={};preflight=None
 if tool:
  mem={k:int(v.split()[0])*1024 for k,v in (l.split(':',1) for l in Path('/proc/meminfo').read_text().splitlines())}
  used=mem['SwapTotal']-mem['SwapFree'];preflight={'mem_available_bytes':mem['MemAvailable'],'swap_used_bytes':used,'swap_total_bytes':mem['SwapTotal'],'pass':mem['MemAvailable']>=45*1024**3 and (used<mem['SwapTotal']/2 if mem['SwapTotal'] else used==0)}
  write(O/f'{tag}.memory-preflight.json',preflight)
  if not preflight['pass']:
   write(O/f'{tag}.qualification.json',{'status':'UNQUALIFIED','rc':None,'summary':None,'filter':FILTER if tool=='racecheck' else None,'oom':False,'reason':'memory preflight failed'});return None
  scope=f'fp8-verify-v2-a-{tag}-{os.getpid()}.scope';scopes.append(scope)
  san=['compute-sanitizer','--tool',tool,'--error-exitcode','97']
  if tool=='racecheck': san+=['--kernel-name',FILTER]
  cmd=['systemd-run','--user','--scope','--unit='+scope,'-p','MemoryMax=48G','-p','MemorySwapMax=16G','-p','ManagedOOMPreference=omit','timeout','--kill-after=30s','5400',*san,*cmd]
 else: cmd=['timeout','--foreground','--kill-after=30s','1800',*cmd]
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
   time.sleep(1)
  code=child.returncode
  if code<0: code=128-code
  stop_child()
 receipt={'rc':code,'revision':'same-binary-fp8-verify-v2','xtask_sha256':EXPECTED[0],'ptx_sha256':EXPECTED[1],'tokens_sha256':sha(tokens),'kv':kv,'mode':mode,'environment':[f'{k}={v}' for k,v in additions.items()],'argv':cmd}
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
   q=load(raw);valid=bool(q) and q.get('completed') is True and q.get('configured_capacity')==capacity and q.get('speculation_mode')=='mtp4' and len(q['repetitions'][0]['generated_token_ids'])==outputs
  except Exception: pass
  names=sorted(set(re.findall(r'(?:in|kernel)\s+(?:kernel\s+)?["\']?([\w]+)',text)) & set(manifest['racecheck_filter_matching_ptx_entries']))
  qual={'status':'UNQUALIFIED' if oom else 'PASS' if code==0 and good and valid else 'FAIL','rc':code,'summary':summary,'filter':FILTER if tool=='racecheck' else None,'oom':oom,'bench_valid':valid,'scope':scope,'memory':memory,'instrumented_kernel_names_observed':names}
  write(O/f'{tag}.qualification.json',qual)
  manifest.setdefault('sanitizer_runs',{})[tag]=qual;write(O/'manifest.json',manifest)
  call(['systemctl','--user','stop',scope])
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
 shutil.copytree(R/'k17408-tools-b',O/'tools')
 shutil.copy2(R/'src/crates/mesh-specialize/KNOWLEDGE/evidence/matched-runner-20261011/w77_check.py',O/'tools/w77_check.py')
 prompts_path=Path('/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927/matched-prompts.json')
 prompts=load(prompts_path)['prompts']
 for name,n in [('pg19-512',512),('wiki-2k',2048),('pg19-8k',8192)]:
  entry=next(q for q in prompts if q['name']==name)
  (O/'inputs'/f'{n}.txt').write_text(','.join(map(str,entry['tokens']))+'\n')
 for n in (512,2048,8192):
  ids=[int(x) for x in (O/'inputs'/f'{n}.txt').read_text().strip().split(',')]
  if len(ids)!=n: raise RuntimeError('wrong input token count')
 helptext=call(['compute-sanitizer','--help']).stdout;(O/'sanitizer-help.txt').write_text(helptext)
 if '--kernel-name arg' not in helptext or 'regex' not in helptext: raise RuntimeError('unsupported sanitizer filter')
 ptx=(V/'bundle/probes.ptx').read_text();names=sorted(n for n in re.findall(r'\.entry\s+(\w+)',ptx) if re.search(FILTER[6:],n))
 manifest={'item':19,'flags':['MESH_SPECIALIZE_KV_FP8_ATTENTION_KERNEL'],'arms':{'off':{},'on':{'MESH_SPECIALIZE_KV_FP8_ATTENTION_KERNEL':'v2'}},'sample_side_mapping':{'ninfer':'OFF v1 unset','ours':'ON v2'},'model_sha256':actual[2],'hashes':dict(zip(['xtask','ptx','model'],actual)),'input_sources':str(prompts_path),'inputs_sha256':{str(n):sha(O/'inputs'/f'{n}.txt') for n in (512,2048,8192)},'racecheck_scope':'filtered','racecheck_filter':['--kernel-name',FILTER],'racecheck_filter_matching_ptx_entries':names,'promotion':False,'decisions':['No rebuild or repository edits; scripts only in V','Direct FP8 and fine verify schedule left at defaults','Normal graph settings unset; sanitizer graph auto/eager off','Selection counts are host partial enqueues including capture, excluding graph replay','Identity divergences reported as DIVERGENT, not harness errors']}
 mem_available=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024
 write(O/'memory-preflight.json',{'mem_available_bytes':mem_available,'required_bytes':45*1024**3})
 if mem_available<45*1024**3: raise RuntimeError('MemAvailable below 45 GiB')
 write(O/'manifest.json',manifest)
 sys.path.insert(0,str(O/'tools'));import stats
 checker=module('w77_check',O/'tools/w77_check.py');cases=[]
 def selected_nodes(value,path='$'):
  found=[]
  if isinstance(value,dict):
   if value.get('env')=='MESH_SPECIALIZE_KV_FP8_ATTENTION_KERNEL': found.append({'path':path,**value})
   for k,v in value.items(): found+=selected_nodes(v,path+'.'+k)
  elif isinstance(value,list):
   for i,v in enumerate(value): found+=selected_nodes(v,path+f'[{i}]')
  return found
 selection={}
 for role in ('on','off'):
  tag='selection-'+role;receipt=run(tag,role,'mtp4','fp8',512)
  q=load(O/'raw'/f'{tag}.json');nodes=selected_nodes(q)
  selection[role]={'rc':receipt['rc'],'nodes':nodes,'selected':sum(x.get('selected',0) for x in nodes),'resolved':any(x.get('resolved') for x in nodes)}
  selection['status']='PASS' if selection.get('on',{}).get('selected',0)>0 and selection['on']['resolved'] and 'off' in selection and selection['off']['selected']==0 else 'NOT-EXERCISED'
  selection['source']='kv_fp8/direct.rs:208-210 record_selected; host enqueues include capture, exclude graph replay'
  write(O/'selection.json',selection)
  if role=='on' and not selection['on']['selected']: raise RuntimeError('NOT-EXERCISED: v2 never selected')
 if selection['status']!='PASS': raise RuntimeError('selection proof failed')
 for mode in ('mtp1','mtp4'):
  for name,n in [('pg19-512',512),('wiki-2k',2048),('pg19-8k',8192)]:
   ident=f'{mode}-{name}';order=['off','on'] if len(cases)%2==0 else ['on','off'];arrays={};errors=[]
   for role in order:
    tag=f'identity-{ident}-{role}';receipt=run(tag,role,mode,'fp8',n)
    try:
     q=checker.read_json(O/'raw'/f'{tag}.json')
     expected={'rc':0,'revision':'same-binary-fp8-verify-v2','xtask_sha256':EXPECTED[0],'ptx_sha256':EXPECTED[1],'tokens_sha256':sha(O/'inputs'/f'{n}.txt'),'kv':'fp8','mode':mode,'input':[int(x) for x in (O/'inputs'/f'{n}.txt').read_text().strip().split(',')],'prompt_tokens':n,'output_tokens':256,'model_sha256':MODEL_EXPECTED}
     arrays[role]=checker.check_role(q,receipt,expected)
     if q['configured_capacity']!=40960: errors.append(role+': wrong capacity')
    except Exception as e: errors.append(role+': '+str(e))
   equal=len(arrays)==2 and arrays['off']==arrays['on'];first=next((i for i,(a,b) in enumerate(zip(arrays.get('off',[]),arrays.get('on',[]))) if a!=b),None)
   cases.append({'case':ident,'order':order,'identical':equal,'count_compared':min((len(a) for a in arrays.values()),default=0),'first_divergence_index':first,'first_divergence':None if first is None else {'index':first,'off':arrays['off'][first],'on':arrays['on'][first]},'failures':errors,'status':'FAIL' if errors else 'PASS' if equal else 'DIVERGENT'})
   write(O/'identity.json',{'cases':cases,'status':'FAIL' if any(c['failures'] for c in cases) else 'UNQUALIFIED' if len(cases)!=6 else 'PASS' if all(c['identical'] for c in cases) else 'DIVERGENT'})
 for tool in ('synccheck','racecheck'):
  for label,graph in (('graph','auto'),('eager','off')): run(f'{tool}_{label}','on','mtp4','fp8',512,16,4096 if tool=='synccheck' else 1024,graph,tool)
 cells=[f'{mode}-fp8,in={n}' for mode in ('mtp1','mtp4') for n in (512,2048,8192)];(O/'cells.txt').write_text('\n'.join(cells)+'\n');(O/'samples.jsonl').write_text('')
 for rep in range(1,8):
  order='AB' if rep%2 else 'BA';roles=['off','on'] if rep%2 else ['on','off']
  for cell in cells if rep%2 else list(reversed(cells)):
   cfg,n=cell.split(',in=');n=int(n);mode=cfg.split('-')[0]
   for pos,role in enumerate(roles):
    tag=f'{cfg}-in{n}-rep{rep}-{role}';receipt=run(tag,role,mode,'fp8',n)
    sample=extract(stats,O/f'{tag}.sample.jsonl',O/'raw'/f'{tag}.json',receipt,'ninfer' if role=='off' else 'ours',cfg,n,rep,order,pos,EXPECTED[1],40960)
    stats.append_jsonl(str(O/'samples.jsonl'),[sample])
  print(f'REP {rep}/7 complete',flush=True)
 for kind,args in [('report',[sys.executable,str(O/'tools/stats.py'),'report','--jsonl',str(O/'samples.jsonl'),'--expect-cells',str(O/'cells.txt'),'--out-md',str(O/'report.md'),'--out-json',str(O/'report.json')]),('gate',[sys.executable,str(O/'tools/report_gate.py'),'--report',str(O/'report.json'),'--samples',str(O/'samples.jsonl'),'--expect-cells',str(O/'cells.txt'),'--required-pairs','7','--out',str(O/'gate.json')])]:
  proc=call(args);(O/f'{kind}.log').write_text(proc.stdout+proc.stderr);write(O/f'{kind}-exit.json',proc.returncode)
 print('REPORT_EXIT='+str(load(O/'report-exit.json'))+' GATE_EXIT='+str(load(O/'gate-exit.json')),flush=True)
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
 result={'selection':(optional('selection.json') or {}).get('status','UNQUALIFIED'),'identity':(optional('identity.json') or {}).get('status','UNQUALIFIED')}
 for tag in ('synccheck_graph','synccheck_eager','racecheck_graph','racecheck_eager'): result[tag]=(optional(tag+'.qualification.json') or {}).get('status','UNQUALIFIED')
 gate=optional('gate.json')
 result['timing_gate']='INCOMPLETE'
 if gate and gate.get('complete') is True:
  if optional('report-exit.json')==0 and optional('gate-exit.json')==0:
   result['timing_gate']='PASS' if gate.get('verdict')=='PASS' else 'parity' if str(gate.get('verdict')).lower()=='parity' else 'FAIL'
  else: result['timing_gate']='FAIL'
 result['promotion']=False;write(O/'result.json',result)
 if not restored: rc=99
 if rc==0 and any(v not in ('PASS','parity') for k,v in result.items() if k!='promotion'): rc=1
 write(O/'task-exit.json',{'exit_code':rc,'rc':rc,'restored':restored,'started':started,'finished':time.strftime('%FT%T')})
 print('EXIT='+str(rc),flush=True)
sys.exit(rc)
PY
