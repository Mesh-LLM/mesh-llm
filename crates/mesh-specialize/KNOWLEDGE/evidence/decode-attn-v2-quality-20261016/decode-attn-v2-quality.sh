#!/usr/bin/env bash
set -euo pipefail
umask 077
export PATH=/usr/local/cuda/bin:/opt/cuda/bin:$PATH
export PYTHONDONTWRITEBYTECODE=1
X=/home/ndizazzo/dev/mesh/worktrees/tiled-default-20261016.ktW548
OUT=$X/decode-attn-v2-quality
mkdir "$OUT"
finish() {
 local rc=$?
 trap - EXIT INT TERM HUP
 if [[ ! -f "$OUT/task-exit.json" ]]; then
  RC="$rc" OUT="$OUT" python3 - <<'FALLBACK'
import json,os
from pathlib import Path
p=Path(os.environ['OUT'])
(p/'cleanup.json').write_text(json.dumps({'services_modified':False,'restored':True,'reason':'exited before Python workload; no services touched'})+'\n')
(p/'task-exit.json').write_text(json.dumps({'exit_code':int(os.environ['RC'])})+'\n')
FALLBACK
 fi
 printf 'EXIT=%s\n' "$rc"
}
trap finish EXIT
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w 7200 9
python3 - <<'PY'
import hashlib,json,math,os,signal,statistics,struct,subprocess,sys,time,traceback
from pathlib import Path
X=Path('/home/ndizazzo/dev/mesh/worktrees/tiled-default-20261016.ktW548'); O=X/'decode-attn-v2-quality'
BASE=Path('/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927')
MODEL=Path('/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer')
EXPECTED=['6b32de6f666634ab59dce28fd03886fb0832578e90dde21da0169c1f5be4a4b5','914ae0802a85ed3961773e48224db7c7908d2d32f201269df564a35d40825d9f','74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82']
UNITS=['ninfer-qwen38.service','battlecity-comfy.service'];initial={};child=None;rc=0;started=time.time();results=[]
def write(p,q): Path(p).write_text(json.dumps(q,indent=2,allow_nan=False)+'\n')
def load(p): return json.loads(Path(p).read_text())
def call(a): return subprocess.run(a,capture_output=True,text=True,timeout=120)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def stop_child():
 global child
 if child is None:return
 try:os.killpg(child.pid,signal.SIGTERM)
 except ProcessLookupError:pass
 try:child.wait(timeout=30)
 except subprocess.TimeoutExpired:
  os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=30)
 child=None
def interrupted(sig,frame):raise SystemExit(128+sig)
for s in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP,signal.SIGALRM):signal.signal(s,interrupted)
signal.alarm(10500)
def run(case,arm):
 global child
 tag=case['id']+'-'+arm; dest=O/'raw'/tag
 env={k:v for k,v in os.environ.items() if not k.startswith('MESH_SPECIALIZE_')}
 additions={'CUDA_VISIBLE_DEVICES':'0','MESH_SPECIALIZE_SPECULATION':'off','MESH_SPECIALIZE_KV_DTYPE':'bf16','MESH_SPECIALIZE_EXECUTION':'stream','MESH_SPECIALIZE_SCORE_MODE':'decode','MESH_SPECIALIZE_DECODE_ATTENTION_KERNEL':arm}
 env.update(additions)
 cmd=[str(X/'bundle/xtask'),'specialize','qwen-model-score','--artifact',str(MODEL),'--streams',str(O/'inputs'/(case['id']+'.json')),'--context','40960','--stride','512','--ptx',str(X/'bundle/probes.ptx'),'--device','0','--output',str(dest)]
 print('RUN',tag,time.strftime('%FT%T'),flush=True);beg=time.time()
 with (O/'raw'/(tag+'.log')).open('w') as log:
  child=subprocess.Popen(['timeout','--foreground','--kill-after=30s','2400',*cmd],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  code=child.wait();stop_child()
 write(O/'raw'/(tag+'.run.json'),{'argv':cmd,'environment':additions,'rc':code,'seconds':time.time()-beg,'owned_setsid':True})
 if code:raise RuntimeError(tag+' failed rc='+str(code))
 q=load(dest/'manifest.json');sf=q['stream_forward'];kernel=sf['split_attention']['decode']['kernel']
 assert q['all_passed'] and q['score_mode']=='decode' and q['execution']=='stream'
 assert kernel==arm and sf['kv_dtype']=='bf16' and sf['split_attention']['capacity']==40960
 assert q['context_tokens']==40960 and q['ptx_sha256']==EXPECTED[1]
 assert q['model_source']['source_sha256']==EXPECTED[2]
 w=q['streams'][0]['windows'];assert len(w)==1 and q['streams'][0]['record_count']==len(case['tokens'])-1
 raw=(dest/(case['id']+'.scores.bin')).read_bytes();record=struct.Struct('<Iff64I64f');assert len(raw)==(len(case['tokens'])-1)*record.size
 rows=[record.unpack_from(raw,i*record.size) for i in range(case['prefix']-1,case['prefix']+511)]
 assert len(rows)==512 and [r[0] for r in rows]==case['tokens'][case['prefix']:]
 assert all(math.isfinite(r[1]) for r in rows)
 proof={'kernel':kernel,'source':str(dest/'manifest.json'),'field':'stream_forward.split_attention.decode.kernel','capacity':sf['split_attention']['capacity'],'kv_dtype':sf['kv_dtype'],'window':w[0]}
 write(O/'raw'/(tag+'.selection.json'),proof)
 print('DONE',tag,'rc=0','seconds='+str(round(time.time()-beg,2)),flush=True)
 return {'mean_nll':statistics.mean(-r[1] for r in rows),'top1':[r[3] for r in rows],'selection':proof}
try:
 (O/'raw').mkdir();(O/'inputs').mkdir()
 actual=[sha(X/'bundle/xtask'),sha(X/'bundle/probes.ptx'),sha(MODEL)]
 write(O/'hash-preflight.json',{'expected':EXPECTED,'actual':actual,'hashes_txt':(X/'bundle/hashes.txt').read_text(),'snapshot_provenance':load(X/'snapshot-provenance.json'),'requested_head':'141c1c75c'})
 assert actual==EXPECTED,'hash mismatch; stop without rebuild'
 for unit in UNITS:
  initial[unit]=call(['systemctl','--user','is-active',unit]).stdout.strip()
  assert initial[unit] in ('active','inactive','failed')
 write(O/'services-before.json',initial)
 for unit,state in initial.items():
  if state=='active':
   p=call(['systemctl','--user','stop',unit]);assert p.returncode==0,p.stderr
 for i in range(30):
  apps=call(['nvidia-smi','-i','0','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader'])
  (O/'gpu0-exclusive.csv').write_text(apps.stdout)
  if apps.returncode==0 and not apps.stdout.strip():break
  time.sleep(1)
 else:raise RuntimeError('GPU0 not exclusive; no unrelated process killed')
 (O/'device.csv').write_text(call(['nvidia-smi','-i','0','--query-gpu=index,name,uuid,driver_version','--format=csv']).stdout)
 streams=load(BASE/'ppl-slice-streams.json')['streams'];matched=load(BASE/'matched-prompts.json')['prompts'];cases=[]
 for n in (512,2048,8192):
  for sid in ('pg19-00','zhwiki-00'):
   s=next(s for s in streams if s['id']==sid);cases.append({'id':sid+'-'+str(n),'domain':s['domain'],'prefix':n,'tokens':s['tokens'][:n+512],'source':str(BASE/'ppl-slice-streams.json'),'offset':0})
 wiki=next(p for p in matched if p['name']=='wiki-32k')['tokens']
 for offset in (0,512):
  tok=wiki[offset:];cases.append({'id':'wiki-long-offset'+str(offset),'domain':'english_reference','prefix':len(tok)-512,'tokens':tok,'source':str(BASE/'matched-prompts.json'),'offset':offset})
 for c in cases:
  assert len(c['tokens'])==c['prefix']+512<=40960
  write(O/'inputs'/(c['id']+'.json'),{'corpus_id':'decode-attn-v2-quality-'+c['id'],'streams':[{'id':c['id'],'domain':c['domain'],'tokens':c['tokens']}]})
 write(O/'manifest.json',{'method':'teacher-forced stream M1 decode; last 512 target records only','cases':[{k:v for k,v in c.items() if k!='tokens'} for c in cases],'hashes':actual,'continuation_tokens':512,'capacity':40960,'ci':'paired Student t, df=7, inputs equally weighted, t=2.364624251','limitations':['Two long-context inputs overlap and share wiki source; input-level CI does not establish corpus generalization.','Scorer has no suffix-only option: all earlier tokens are teacher-forced M1 too; final 512 rows only enter metrics.','No greedy generation performed; divergence denotes top1 on identical forced histories, not free-running divergence.','Bundle hashes match user pin; snapshot provenance names 9843f3c79 rather than requested HEAD 141c1c75c.']})
 for i,c in enumerate(cases):
  arms={}
  for arm in (('v1','v2') if i%2==0 else ('v2','v1')):arms[arm]=run(c,arm)
  a,b=arms['v1'],arms['v2'];first=next((j for j,(u,v) in enumerate(zip(a['top1'],b['top1'])) if u!=v),None)
  results.append({'input':c['id'],'prefix_tokens':c['prefix'],'scored_tokens':512,'v1_nll':a['mean_nll'],'v2_nll':b['mean_nll'],'delta_v2_minus_v1':b['mean_nll']-a['mean_nll'],'first_top1_divergence_index_zero_based':first,'top1_agreement':sum(u==v for u,v in zip(a['top1'],b['top1']))/512,'top1_agreement_up_to_divergence':1.0,'selection':{k:arms[k]['selection'] for k in arms}})
  write(O/'partial.json',results)
 deltas=[r['delta_v2_minus_v1'] for r in results];mean=statistics.mean(deltas);half=2.364624251*statistics.stdev(deltas)/math.sqrt(8);ci=[mean-half,mean+half]
 acceptable=abs(mean)<=0.002 and (ci[0]<=0<=ci[1] or mean<0)
 aggregate={'inputs':8,'scored_tokens_per_arm':4096,'v1_nll':statistics.mean(r['v1_nll'] for r in results),'v2_nll':statistics.mean(r['v2_nll'] for r in results),'delta_v2_minus_v1':mean,'paired_95_ci':ci,'verdict':'ACCEPTABLE' if acceptable else 'NOT ACCEPTABLE','rule':'abs(mean delta)<=0.002 and (CI includes 0 or v2 mean NLL lower)','promotion_decided':False,'first_top1_divergence_indices':[r['first_top1_divergence_index_zero_based'] for r in results]}
 write(O/'quality.json',{'method':'teacher-forced decode NLL','inputs':results,'aggregate':aggregate,'limitations':load(O/'manifest.json')['limitations']})
 lines=['# Decode attention v2 quality','','Teacher-forced stream M1, BF16 KV, speculation off, capacity 40960. Final 512 targets per input.','','| Input | Prefix | v1 NLL | v2 NLL | Delta | First top1 divergence (0-based) | Top1 agreement |','|---|---:|---:|---:|---:|---:|---:|']
 for r in results:lines.append(f"| {r['input']} | {r['prefix_tokens']} | {r['v1_nll']:.9f} | {r['v2_nll']:.9f} | {r['delta_v2_minus_v1']:+.9f} | {r['first_top1_divergence_index_zero_based']} | {r['top1_agreement']:.6f} |")
 lines+=['',f'Mean paired delta: {mean:+.9f} nats/token; paired 95% t CI [{ci[0]:+.9f}, {ci[1]:+.9f}].',f"Rule verdict: {aggregate['verdict']}. No promotion decision.",'','Selection proven for each run in raw/*.selection.json and raw/*/manifest.json.','Top1 agreement before first forced-history divergence is 1.0; no free-running divergence measured.','']+load(O/'manifest.json')['limitations']
 (O/'quality.md').write_text('\n'.join(lines)+'\n');print(json.dumps(aggregate),flush=True)
except SystemExit as e:rc=int(e.code or 0)
except BaseException:
 rc=2;write(O/'runner-error.json',{'traceback':traceback.format_exc()});print(traceback.format_exc(),flush=True)
finally:
 signal.alarm(0)
 for s in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP,signal.SIGALRM):signal.signal(s,signal.SIG_IGN)
 restored=True;stopped=True;health='000';errors=[]
 try:stop_child()
 except BaseException as e:stopped=False;errors.append(repr(e))
 for unit,state in initial.items():
  if state=='active':
   try:
    p=call(['systemctl','--user','start',unit]);restored=restored and p.returncode==0
   except BaseException as e:restored=False;errors.append(repr(e))
 for attempt in range(180 if initial.get(UNITS[0])=='active' else 1):
  try:health=call(['curl','-s','-o','/dev/null','-w','%{http_code}','--max-time','2','http://127.0.0.1:1235/health']).stdout
  except BaseException:health='000'
  if health=='200':break
  time.sleep(1)
 after={u:call(['systemctl','--user','is-active',u]).stdout.strip() for u in UNITS}
 restored=restored and stopped and (not initial or initial==after) and (initial.get(UNITS[0])!='active' or health=='200')
 write(O/'cleanup.json',{'restored':restored,'owned_processes_stopped':stopped,'services_before':initial,'services_after':after,'health_http':health,'errors':errors})
 if not restored:rc=99
 write(O/'task-exit.json',{'exit_code':rc,'started':started,'finished':time.time(),'restored':restored})
sys.exit(rc)
PY
