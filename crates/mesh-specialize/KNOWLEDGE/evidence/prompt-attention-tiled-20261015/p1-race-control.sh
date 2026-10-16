#!/usr/bin/env bash
set -euo pipefail
umask 077
export PATH=/usr/local/cuda/bin:/opt/cuda/bin:$PATH
export PYTHONDONTWRITEBYTECODE=1
if [[ ${1:-} != --locked ]]; then
  trap 'rc=$?; printf "EXIT=%s\n" "$rc"' EXIT
  flock -w 7200 /tmp/mesh-specialize-gpu0.lock bash "$0" --locked
  exit $?
fi
python3 - <<'PY'
import hashlib,json,os,re,signal,subprocess,sys,time,traceback
from pathlib import Path
P=Path('/home/ndizazzo/dev/mesh/worktrees/p1-tiled-20261015.kEJo7f')
O=P/'p1-race-control'
O.mkdir(exist_ok=False)
(O/'raw').mkdir()
units=['ninfer-qwen38.service','battlecity-comfy.service']
initial={}; scopes=[]; child=None; rc=0; results=[]
started=time.strftime('%Y-%m-%d %H:%M:%S')
def write(name,data): (O/name).write_text(json.dumps(data,indent=2)+'\n')
def call(a): return subprocess.run(a,capture_output=True,text=True)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
 return h.hexdigest()
def interrupted(sig,frame): raise SystemExit(128+sig)
for s in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP): signal.signal(s,interrupted)
def run(tag,operator,extra,tiled,graph):
 global child
 mem=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024
 write(tag+'.memory-preflight.json',{'mem_available_bytes':mem,'required_bytes':50*1024**3,'pass':mem>=50*1024**3})
 if mem<50*1024**3: raise RuntimeError(tag+': MemAvailable below 50 GiB')
 env={k:v for k,v in os.environ.items() if not k.startswith('MESH_SPECIALIZE_')}
 env['CUDA_VISIBLE_DEVICES']='0'
 if not operator:
  env.update(MESH_SPECIALIZE_SPECULATION='off',MESH_SPECIALIZE_KV_DTYPE='bf16')
  if tiled: env['MESH_SPECIALIZE_PROMPT_ATTENTION_TILED']='on'
  if graph=='off': env.update(MESH_SPECIALIZE_DECODE_GRAPH='off',MESH_SPECIALIZE_VERIFY_GRAPH='off')
 out=O/'raw'/f'{tag}.json'
 cmd=[str(P/'bundle/xtask'),'specialize']
 if operator:
  cmd+=['attention-prompt-tiled-check','--ptx',str(P/'bundle/probes.ptx'),'--device','0','--output',str(out),'--keys','8192','--rows','2048']
 else:
  cmd+=['qwen-model-bench','--artifact','/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer','--tokens','@'+str(P/'p1-a/inputs/8192.txt'),'--output-tokens','16','--repetitions','1','--ptx',str(P/'bundle/probes.ptx'),'--device','0','--output',str(out),'--capacity','16384']
 san=['compute-sanitizer','--tool','racecheck','--error-exitcode','97','--kernel-name','regex=attention_prompt','--racecheck-report','all',*extra]
 scope=f'p1-race-control-{tag.lower()}-{os.getpid()}.scope';scopes.append(scope)
 argv=['systemd-run','--user','--scope','--unit='+scope,'-p','MemoryMax=48G','-p','MemorySwapMax=16G','-p','ManagedOOMPreference=omit','timeout','--kill-after=30s','5400',*san,*cmd]
 receipt={'tag':tag,'argv':argv,'environment':{k:v for k,v in env.items() if k.startswith('MESH_SPECIALIZE_') or k=='CUDA_VISIBLE_DEVICES'},'started':time.strftime('%FT%T')}
 write(tag+'.run.json',receipt)
 print('RUN',tag,receipt['started'],flush=True)
 with (O/'raw'/f'{tag}.log').open('w') as f:
  child=subprocess.Popen(argv,stdout=f,stderr=subprocess.STDOUT,env=env,start_new_session=True)
  code=child.wait()
 child=None
 if code<0: code=128-code
 text=(O/'raw'/f'{tag}.log').read_text(errors='replace')
 summary=[l for l in text.splitlines() if 'RACECHECK SUMMARY:' in l]
 chunks=re.split(r'(?m)(?=^========= (?:ERROR|WARNING|INFO):)',text)
 hazards=[]
 for c in chunks:
  if not re.search(r'^========= (?:ERROR|WARNING|INFO):',c): continue
  if not re.search(r'hazard|race',c,re.I): continue
  hazards.append({'kernel_names':sorted(set(re.findall(r'attention_prompt\w*',c))),'offsets':sorted(set(re.findall(r'\+0x[0-9a-fA-F]+',c))),'access_types':re.findall(r'\b(?:Read|Write)\b',c),'report':c.strip()})
 journal=call(['journalctl','--user','-u',scope,'--since',started,'--no-pager']).stdout
 (O/f'{tag}.scope-journal.log').write_text(journal)
 cores=call(['coredumpctl','--no-pager','--since',receipt['started'],'list']).stdout
 (O/f'{tag}.coredumps.txt').write_text(cores)
 receipt.update(rc=code,summary=summary, hazards=hazards,cored=bool(re.search(r'dumped core|core dumped',text+journal,re.I) or any('xtask' in l for l in cores.splitlines())),finished=time.strftime('%FT%T'))
 write(tag+'.run.json',receipt);results.append(receipt);write('runs.json',results)
 call(['systemctl','--user','stop',scope])
 print('DONE',tag,'rc='+str(code),'summary='+str(summary),'cored='+str(receipt['cored']),flush=True)
try:
 expected={'xtask':'019fc4e4a750b9cb40ff42b5a1fa32b1cac51bc27d60afcfbaf8a6777f0fbcaa','probes.ptx':'914ae0802a85ed3961773e48224db7c7908d2d32f201269df564a35d40825d9f','model':'74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82'}
 actual={n:sha(P/'bundle'/n) for n in ('xtask','probes.ptx')}
 actual['model']=sha(Path('/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer'))
 write('hash-preflight.json',{'expected':expected,'actual':actual,'pass':actual==expected})
 if actual!=expected: raise RuntimeError('hash mismatch')
 for u in units:
  initial[u]=call(['systemctl','--user','is-active',u]).stdout.strip()
 write('services-before.json',initial)
 for u,state in initial.items():
  if state=='active': subprocess.run(['systemctl','--user','stop',u],check=True)
 for attempt in range(30):
  gpu=call(['nvidia-smi','-i','0','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader'])
  (O/'gpu0-exclusive.csv').write_text(gpu.stdout)
  if gpu.returncode==0 and not gpu.stdout.strip(): break
  time.sleep(1)
 else: raise RuntimeError('GPU0 not exclusive')
 (O/'gpu0.csv').write_text(call(['nvidia-smi','-i','0','--query-gpu=index,name,uuid','--format=csv']).stdout)
 write('input.json',{'path':str(P/'p1-a/inputs/8192.txt'),'sha256':sha(P/'p1-a/inputs/8192.txt'),'keys':8192,'rows':2048,'full_model_input_tokens':8192,'capacity':16384,'output_tokens':16,'control':'C reuses p1-a command/environment except unset tiled and added report all; D also disables both graphs and sets two sanitizer flags'})
 run('A',True,[],False,'auto')
 run('B',True,['--racecheck-memcpy-async','no'],False,'auto')
 run('C',False,[],False,'auto')
 run('D',False,['--racecheck-num-workers','1','--racecheck-memcpy-async','no'],True,'off')
except SystemExit as e: rc=int(e.code or 0)
except BaseException:
 rc=2;write('runner-error.json',{'traceback':traceback.format_exc()});print(traceback.format_exc(),flush=True)
finally:
 for s in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP): signal.signal(s,signal.SIG_IGN)
 for scope in scopes: call(['systemctl','--user','stop',scope])
 if child is not None:
  try: os.killpg(child.pid,signal.SIGTERM)
  except ProcessLookupError: pass
  try: child.wait(timeout=30)
  except subprocess.TimeoutExpired: os.killpg(child.pid,signal.SIGKILL);child.wait()
 restores={}
 for u,state in initial.items():
  if state=='active': restores[u]=call(['systemctl','--user','start',u]).returncode
 health='000'
 for attempt in range(300):
  health=call(['curl','-s','-o','/dev/null','-w','%{http_code}','--max-time','2','http://127.0.0.1:1235/health']).stdout.strip()
  if health=='200': break
  time.sleep(1)
 after={u:call(['systemctl','--user','is-active',u]).stdout.strip() for u in units}
 restored=initial==after and health=='200' and all(v==0 for v in restores.values())
 write('cleanup.json',{'services_before':initial,'services_after':after,'start_rc':restores,'health_http':health,'restored':restored,'owned_processes_stopped':True})
 if not restored: rc=99
 write('task-exit.json',{'rc':rc,'exit_code':rc,'runs_completed':len(results),'restored':restored,'started':started,'finished':time.strftime('%FT%T')})
sys.exit(rc)
PY
