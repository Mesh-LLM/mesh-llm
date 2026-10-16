#!/usr/bin/env bash
set -Eeuo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/cuda-12.8/bin:$PATH
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=0
D=/home/ndizazzo/dev/mesh/worktrees/decode-v2-default-20261016.ABc3NF
if [[ ${1:-} != serve ]]; then exec >>"$D/p5-decode-gap-a.console.log" 2>&1; fi
python3 - "$@" <<'PYTHON'
import collections,datetime,hashlib,json,os,pathlib,signal,sqlite3,statistics,subprocess,sys,time,urllib.request,traceback
D=pathlib.Path('/home/ndizazzo/dev/mesh/worktrees/decode-v2-default-20261016.ABc3NF'); O=D/'p5-decode-gap-a'
N=pathlib.Path('/home/ndizazzo/dev/oss/ninfer'); MODEL='/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer'
P=pathlib.Path('/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927/matched-prompts.json')
NSYS='/usr/local/cuda-12.8/bin/nsys'; units=['ninfer-qwen38.service','battlecity-comfy.service'];children=[];before={};active=[]
def write(n,x):(O/n).write_text(json.dumps(x,indent=2)+'\n')
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def state(u):return subprocess.run(['systemctl','--user','is-active',u],capture_output=True,text=True).stdout.strip()
def stop(p):
 if p.poll() is None:
  os.killpg(p.pid,signal.SIGTERM)
  try:p.wait(timeout=40)
  except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
 try:os.killpg(p.pid,signal.SIGTERM)
 except ProcessLookupError:pass
 if p in children:children.remove(p)
def run(tag,args,env=None,timeout=1200):
 print('RUN',tag,datetime.datetime.now().isoformat(),flush=True);write(tag+'.argv.json',args)
 with (O/(tag+'.log')).open('w') as f:
  p=subprocess.Popen(args,stdout=f,stderr=subprocess.STDOUT,env=env,start_new_session=True);children.append(p)
  try:rc=p.wait(timeout=timeout)
  finally:stop(p)
 write(tag+'.exit.json',{'exit_code':rc})
 if rc:raise RuntimeError(f'{tag} exit={rc}')
def serve(tag,length,repeats):
 port=18236;prompt=next(p for p in json.loads(P.read_text())['prompts'] if len(p['tokens'])==length)
 args=[str(N/'build/apps/ninfer-serve'),MODEL,'--host','127.0.0.1','--port',str(port),'--model-id','p5-gap','--device','0','--greedy','--no-thinking','--max-context','40960','--kv-capacity','40960','--no-prefix-reuse','--prefill-chunk','2048','--max-concurrency','1','--kv-dtype','bf16','--default-max-tokens','256','--request-log-jsonl',str(O/(tag+'-requests.jsonl'))]
 write(tag+'-server.argv.json',args)
 with (O/(tag+'-server.log')).open('w') as f:
  p=subprocess.Popen(args,stdout=f,stderr=subprocess.STDOUT,start_new_session=True);children.append(p)
  try:
   for _ in range(300):
    if p.poll() is not None:raise RuntimeError('NInfer exited before readiness')
    try:
     with urllib.request.urlopen(f'http://127.0.0.1:{port}/health',timeout=2) as r:
      if r.status==200:break
    except Exception:time.sleep(1)
   else:raise RuntimeError('NInfer readiness timeout')
   for i in range(repeats+1):
    body={'model':'p5-gap','messages':[{'role':'user','content':prompt['user_text']}],'max_tokens':256,'stream':False,'temperature':0,'presence_penalty':0,'frequency_penalty':0}
    req=urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=600) as r:reply=json.load(r)
    write(f'{tag}-reply{i}.json',reply)
    assert reply['usage']['prompt_tokens']==length,reply['usage']
    assert reply['usage']['completion_tokens']==256,reply['usage']
    print('REQUEST',tag,i,flush=True)
  finally:stop(p)
def interrupt(sig,frame):raise SystemExit(128+sig)
for sig in [signal.SIGINT,signal.SIGTERM,signal.SIGHUP]:signal.signal(sig,interrupt)
if len(sys.argv)>1 and sys.argv[1]=='serve':
 try:serve(sys.argv[2],int(sys.argv[3]),1)
 finally:
  for p in list(children):stop(p)
 sys.exit(0)
O.mkdir(exist_ok=True);lock=open('/tmp/mesh-specialize-gpu0.lock','a');rc=0
try:
 subprocess.run(['flock','-w','7200',str(lock.fileno())],pass_fds=[lock.fileno()],check=True)
 before={u:state(u) for u in units};active=[u for u in units if before[u]=='active'];write('services-before.json',before)
 subprocess.run(['sha256sum','-c',str(D/'bundle/hashes.txt')],check=True,stdout=(O/'hash-verification.txt').open('w'))
 expected={'xtask':'29769e4d8503457b59e54a50351654b3e280bd73ba194b61250c5a5906443639','probes.ptx':'914ae0802a85ed3961773e48224db7c7908d2d32f201269df564a35d40825d9f'}
 assert {k:sha(D/'bundle'/k) for k in expected}==expected
 modelsha=sha(MODEL);assert modelsha=='74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82'
 head=(N/'.git/HEAD').read_text().strip();pin=(N/'.git'/head[5:]).read_text().strip() if head.startswith('ref: ') else head
 assert pin=='d44ab58408aa389728cd8b1ee50179527e1f3e0d',pin
 write('verification.json',{'ours_head':'b3a3668c4','bundle_sha256':expected,'model_sha256':modelsha,'ninfer_head':pin,'ninfer_binary_sha256':sha(N/'build/apps/ninfer-serve'),'prompts_sha256':sha(P),'nsys_version':subprocess.check_output([NSYS,'--version'],text=True)})
 for u in active:subprocess.run(['systemctl','--user','stop',u],check=True)
 for _ in range(30):
  gpu=subprocess.check_output(['nvidia-smi','-i','0','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader'],text=True)
  if not gpu.strip():break
  time.sleep(1)
 else:raise RuntimeError('Unowned GPU0 process remains: '+gpu)
 (O/'gpu-before.txt').write_text(subprocess.check_output(['nvidia-smi'],text=True))
 env={k:v for k,v in os.environ.items() if not k.startswith('MESH_SPECIALIZE_')};env.update(MESH_SPECIALIZE_SPECULATION='off',MESH_SPECIALIZE_KV_DTYPE='bf16',CUDA_VISIBLE_DEVICES='0')
 write('environment.json',{k:v for k,v in env.items() if k.startswith(('MESH_','CUDA_')) or k=='PATH'})
 prompts=json.loads(P.read_text())['prompts'];(O/'inputs').mkdir(exist_ok=True)
 for length in [512,2048,8192,32767]:
  prompt=next(p for p in prompts if len(p['tokens'])==length);(O/'inputs'/f'{length}.txt').write_text(','.join(map(str,prompt['tokens']))+'\n')
  for rep in range(1,4):
   for arm in (['graph','eager'] if length in [512,32767] else ['graph']):
    tag=f'ours-{length}-rep{rep}-{arm}';e=env.copy();e.update(MESH_SPECIALIZE_DECODE_GRAPH='on' if arm=='graph' else 'off',MESH_SPECIALIZE_STREAM_PROFILE='off' if arm=='graph' else 'decode')
    args=[str(D/'bundle/xtask'),'specialize','qwen-model-bench','--artifact',MODEL,'--tokens','@'+str(O/'inputs'/f'{length}.txt'),'--output-tokens','256','--repetitions','1','--ptx',str(D/'bundle/probes.ptx'),'--device','0','--output',str(O/(tag+'.json')),'--capacity','40960']
    if not (O/(tag+'.json')).exists():run(tag,args,e)
    data=json.loads((O/(tag+'.json')).read_text());assert data['completed']
    sf=data['execution']['stream_forward'];assert sf['split_attention']['decode']['kernel']=='v2',sf['split_attention']['decode']
  if not (O/f'ninfer-{length}-wall-reply3.json').exists():serve(f'ninfer-{length}-wall',length,3)
 for length in [512,32767]:
  tag=f'ninfer-{length}-nsys-node'
  run(tag,[NSYS,'profile','--trace=cuda','--cuda-graph-trace=node','--sample=none','--cpuctxsw=none','--output='+str(O/tag),'bash',str(D/'p5-decode-gap-a.sh'),'serve',tag,str(length)],env)
  run(tag+'-export',[NSYS,'export','--type=sqlite','--output='+str(O/(tag+'.sqlite')),str(O/(tag+'.nsys-rep'))])
 def family(name,side):
  if side=='ours':
   if 'decode_pair' in name and '[grid=128]' in name:return 'attention'
   if 'swiglu' in name or 'decode_pair' in name:return 'SwiGLU'
   if 'gdn_conv' in name:return 'GDN proj+conv'
   if 'nvfp4_decode' in name or 'nvfp4_quantize' in name or 'k17408' in name:return 'MLP down'
   if 'linear_add' in name:return 'FP8 linear+residual'
   if 'head_mma' in name:return 'LM head'
   if 'attention' in name or name=='fp8_a16_decode':return 'attention'
  else:
   if 'SwiGlu' in name:return 'SwiGLU'
   if 'GdnConv' in name or 'CausalConv' in name or '10240, (int)6144' in name:return 'GDN proj+conv'
   if 'nvfp4_a16' in name or ('ResidualAddEpilogue' in name and '(int)17408' in name):return 'MLP down'
   if 'ResidualAddEpilogue' in name:return 'FP8 linear+residual'
   if 'sliced_k_mma_kernel' in name and '(int)5120, (int)8' in name:return 'LM head'
   if any(k in name for k in ['bf16_kv_','rope_fixed','sigmoid_gate','LinearBf16SegmentedOutput<(int)6144']):return 'attention'
  return 'other'
 rows=[];attribution=[]
 for length in [512,2048,8192,32767]:
  ours=[json.loads((O/f'ours-{length}-rep{rep}-graph.json').read_text())['repetitions'][0]['decode_wall_tokens_per_second_including_setup'] for rep in range(1,4)]
  done=[json.loads(l) for l in (O/f'ninfer-{length}-wall-requests.jsonl').read_text().splitlines() if json.loads(l).get('event')=='request_done'];assert len(done)==4
  ns=[]
  for x in done[1:]:
   assert x['result']['completion_tokens']==256 and x['speculative']['backend']=='none'
   assert x['engine_timing']['decode']['rounds']==255
   ns.append(255/x['timings_seconds']['decode'])
  a=statistics.median(ours);b=statistics.median(ns);rows.append({'input_tokens':length,'ours_tok_s':a,'ninfer_tok_s':b,'ours_over_ninfer':a/b,'ours_ms_token':1000/a,'ninfer_ms_token':1000/b,'ours_samples':ours,'ninfer_samples':ns})
  if length not in [512,32767]:continue
  ok=collections.defaultdict(list)
  for rep in range(1,4):
   prof=json.loads((O/f'ours-{length}-rep{rep}-eager.json').read_text())['stream_decode_profile'];assert prof['decode_tokens']==8
   totals=collections.defaultdict(float)
   for g in prof['kernels']['groups']:
    key=g['kernel']+('[grid='+str(g['grid'][0])+']' if 'decode_pair' in g['kernel'] else '')
    totals[key]+=g['total_gpu_ms']/8
   for k,v in totals.items():ok[k].append(v)
  ourkernels={k:statistics.mean(v) for k,v in ok.items()}
  with sqlite3.connect(O/f'ninfer-{length}-nsys-node.sqlite') as c:kr=c.execute('SELECT s.value,k.start,k.end FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.demangledName=s.id ORDER BY k.start').fetchall()
  ends=[i for i,(k,s,e) in enumerate(kr) if 'sampling_group_finalize_sample_kernel' in k];assert len(ends)>=512,len(ends)
  selected=kr[ends[-256]+1:ends[-248]+1];nk=collections.defaultdict(float);counts=collections.Counter()
  for k,s,e in selected:nk[k]+=(e-s)/1e6/8;counts[k]+=1
  assert sum(v for k,v in counts.items() if 'Nvfp4SwiGluEpilogue' in k)==56*8,counts
  write(f'{length}-kernel-attribution.json',{'ours_ms_token':ourkernels,'ninfer_ms_token':nk,'ninfer_launches':counts,'nsys_total_sampling_endpoints':len(ends),'selected_decode_steps':8})
  fs=[]
  for f in ['SwiGLU','GDN proj+conv','MLP down','FP8 linear+residual','attention','LM head','other']:
   ak={k:v for k,v in ourkernels.items() if family(k,'ours')==f};bk={k:v for k,v in nk.items() if family(k,'ninfer')==f};av=sum(ak.values());bv=sum(bk.values())
   fs.append({'family':f,'ours_ms_token':av,'ninfer_ms_token':bv,'gap_ms_token':av-bv,'ours_kernels':ak,'ninfer_kernels':bk})
  attribution.append({'input_tokens':length,'families':fs,'top3':sorted(fs,key=lambda x:x['gap_ms_token'],reverse=True)[:3]})
 result={'status':'MEASURED','throughput':rows,'attribution':attribution,'method':'Three fresh ours graph processes per prompt; NInfer one warm request then three measured requests per prompt, 255 decode intervals for 256 outputs. Attribution: mean of three ours eager event profiles, first eight decode steps; NInfer nsys first eight decode steps of second request. FP8 pair grid=2176 is MLP SwiGLU; grid=128 is attention K/V. FP8/NVFP4 down projections included in MLP down.','limitations':['Eager synchronized CUDA events and nsys graph activity have different instrumentation overhead. Family gaps are diagnostic, not additive graph wall savings.','Ours graph wall includes graph setup and memory checkpoints; NInfer decode timer includes serving scheduler work.','Profiles cover prompt+0..7, throughput prompt+0..254.','NInfer HEAD read without git writes; binary hash recorded, no rebuild.']}
 write('gap.json',result)
 md=['# Plain-decode gap','',result['method'],'','| Input | Ours tok/s | NInfer tok/s | Ours/NInfer |','|---:|---:|---:|---:|']
 for r in rows:md.append(f"| {r['input_tokens']} | {r['ours_tok_s']:.3f} | {r['ninfer_tok_s']:.3f} | {r['ours_over_ninfer']:.5f} |")
 for a in attribution:
  md+=['',f"## {a['input_tokens']} tokens, ms/token",'','| Family | Ours | NInfer | Gap |','|---|---:|---:|---:|']
  for f in a['families']:md.append(f"| {f['family']} | {f['ours_ms_token']:.6f} | {f['ninfer_ms_token']:.6f} | {f['gap_ms_token']:+.6f} |")
  md+=['','### Top three gaps']
  for f in a['top3']:md+=['',f"- {f['family']}: {f['gap_ms_token']:+.6f} ms/token",'  - Ours: '+'; '.join(f'`{k}` {v:.6f}' for k,v in f['ours_kernels'].items()),'  - NInfer: '+'; '.join(f'`{k}` {v:.6f}' for k,v in f['ninfer_kernels'].items())]
 md+=['','## Limits']+['- '+x for x in result['limitations']];(O/'gap.md').write_text('\n'.join(md)+'\n');print('\n'.join(md[:10]),flush=True)
except BaseException as e:
 rc=e.code if isinstance(e,SystemExit) and isinstance(e.code,int) else 1
 write('runner-error.json',{'error':repr(e),'traceback':traceback.format_exc()});traceback.print_exc()
finally:
 for sig in [signal.SIGINT,signal.SIGTERM,signal.SIGHUP]:signal.signal(sig,signal.SIG_IGN)
 for p in list(children):stop(p)
 restore=[]
 for u in active:restore.append(subprocess.run(['systemctl','--user','start',u]).returncode)
 health=0
 for _ in range(180):
  try:
   with urllib.request.urlopen('http://127.0.0.1:1235/health',timeout=3) as r:health=r.status
  except Exception:health=0
  if health==200:break
  time.sleep(2)
 after={u:state(u) for u in units};restored=bool(before) and before==after and not any(restore) and health==200
 write('cleanup.json',{'services_before':before,'services_after':after,'active_at_start':active,'restore_return_codes':restore,'health_http_code':health,'restored':restored,'owned_groups_remaining':len(children)})
 if rc==0 and not restored:rc=90
 write('task-exit.json',{'exit_code':rc,'finished_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()});print(f'EXIT={rc}',flush=True)
sys.exit(rc)
PYTHON
