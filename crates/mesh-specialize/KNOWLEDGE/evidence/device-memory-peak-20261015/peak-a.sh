#!/usr/bin/env bash
set -Eeuo pipefail
export PATH=/usr/local/cuda/bin:/opt/cuda/bin:$PATH PYTHONDONTWRITEBYTECODE=1
exec python3 - <<'PY'
import fcntl, hashlib, json, os, signal, subprocess, sys, time, traceback
from pathlib import Path

Z=Path('/home/ndizazzo/dev/mesh/worktrees/peak-20261015.aJVNNi')
O=Z/'peak-a'
O.mkdir()
UNITS=['ninfer-qwen38.service','battlecity-comfy.service']
CATS=['target_kv','draft_kv','arena','pool_parked','other','weights','total']
MODEL=Path('/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer')
SOURCE=Path('/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927/matched-prompts.json')
initial={}; child=None; monitor=None; locked=False; rc=0; cells=[]; hashes={}
started=time.strftime('%FT%T')
def write(p,x):
    Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def call(argv):
    return subprocess.run(argv,capture_output=True,text=True,timeout=60)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def state(u): return call(['systemctl','--user','is-active',u]).stdout.strip()
def interrupt(s,f): raise SystemExit(128+s)
for s in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP): signal.signal(s,interrupt)
def stop(p):
    if p is None: return
    if p.poll() is None:
        os.killpg(p.pid,signal.SIGTERM)
        try: p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid,signal.SIGKILL); p.wait(timeout=30)
def gpu_used():
    p=call(['nvidia-smi','-i','0','--query-gpu=memory.used','--format=csv,noheader,nounits'])
    if p.returncode: raise RuntimeError(p.stderr)
    return int(p.stdout.strip())
def summarize():
    result={'root':str(Z),'hashes':hashes,'cells':cells,'started':started,
            'notes':['Category high-water marks are independent and must not be summed.',
                     'Total includes weights. NVIDIA gap is sampled device-used maximum minus total high-water, not an independent context-overhead measurement.',
                     'nvidia-smi memory.used samples GPU0 every 100 ms during each benchmark process.']}
    write(O/'peak.json',result)
    lines=['# Item 21 device-memory high-water','', 'All memory values in MiB. Total includes weights. Category peaks are independent.','',
           '| Mode | KV | Input | target_kv | draft_kv | arena | pool_parked | other | weights | total | NVIDIA max |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for c in cells:
        vals=[f"{c['peak'][k]['high_water_bytes']/1048576:.2f}" for k in CATS] if c.get('peak') else ['NA']*7
        lines.append('| '+' | '.join([c['mode'],c['kv'],str(c['input_tokens']),*vals,str(c.get('nvidia_smi_max_mib','NA'))])+' |')
    lines+=['','Reset points, reset baselines, transient_peak_measured, sample files, and run receipts are retained in peak.json and raw reports.']
    (O/'peak.md').write_text('\n'.join(lines)+'\n')
try:
    assert (Z/'build.rc').read_text().strip()=='0','build failed'
    assert (Z/'tests/driver_memory.rc').read_text().strip()=='0','tests failed'
    hashes={n:sha(p) for n,p in [('xtask',Z/'bundle/xtask'),('probes.ptx',Z/'bundle/probes.ptx'),('model',MODEL),('matched_prompts',SOURCE),('source_archive',Z/'peak-wt.tar.gz')]}
    write(O/'hashes.json',hashes)
    assert hashes['model']=='74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82','model hash mismatch'
    (O/'inputs').mkdir();(O/'raw').mkdir()
    prompts=json.loads(SOURCE.read_text())['prompts']
    for name,n in [('pg19-8k',8192),('wiki-32k',32767)]:
        ids=next(p['tokens'] for p in prompts if p['name']==name)
        assert len(ids)==n
        (O/'inputs'/f'{n}.txt').write_text(','.join(map(str,ids))+'\n')
    lock=open('/tmp/mesh-specialize-gpu0.lock','a')
    print('WAIT_GPU_LOCK',flush=True)
    fcntl.flock(lock,fcntl.LOCK_EX);locked=True
    initial={u:state(u) for u in UNITS}
    write(O/'services-before.json',initial)
    assert all(s in ('active','inactive','failed') for s in initial.values()),initial
    for u,s in initial.items():
        if s=='active':
            p=call(['systemctl','--user','stop',u]);assert p.returncode==0,p.stderr
    for _ in range(30):
        p=call(['nvidia-smi','-i','0','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader'])
        (O/'gpu0-exclusive.csv').write_text(p.stdout)
        if p.returncode==0 and not p.stdout.strip(): break
        time.sleep(1)
    else: raise RuntimeError('GPU0 not exclusive')
    (O/'device.csv').write_text(call(['nvidia-smi','-i','0','--query-gpu=index,name,uuid,driver_version,memory.used','--format=csv']).stdout)
    for mode in ('off','mtp1','mtp4'):
        for kv in ('bf16','fp8'):
            for n in (8192,32767):
                tag=f'{mode}-{kv}-{n}';raw=O/'raw'/f'{tag}.json';samples=O/'raw'/f'{tag}.nvidia.csv'
                env={k:v for k,v in os.environ.items() if not k.startswith('MESH_SPECIALIZE_')}
                additions={'CUDA_VISIBLE_DEVICES':'0','MESH_SPECIALIZE_SPECULATION':mode,'MESH_SPECIALIZE_KV_DTYPE':kv}
                env.update(additions)
                cmd=[str(Z/'bundle/xtask'),'specialize','qwen-model-bench','--artifact',str(MODEL),'--tokens','@'+str(O/'inputs'/f'{n}.txt'),'--output-tokens','256','--repetitions','1','--ptx',str(Z/'bundle/probes.ptx'),'--device','0','--output',str(raw),'--capacity','40960']
                cell={'cell':tag,'mode':mode,'kv':kv,'input_tokens':n,'output_tokens':256,'capacity':40960,'report':str(raw),'samples':str(samples),'environment':additions,'argv':cmd,'nvidia_smi_before_mib':gpu_used()}
                print('RUN',tag,time.strftime('%FT%T'),flush=True)
                t=time.monotonic()
                with samples.open('w') as sf,(O/'raw'/f'{tag}.nvidia.stderr').open('w') as se,(O/'raw'/f'{tag}.log').open('w') as lf:
                    monitor=subprocess.Popen(['nvidia-smi','-i','0','--query-gpu=timestamp,memory.used','--format=csv,noheader,nounits','--loop-ms=100'],stdout=sf,stderr=se,start_new_session=True)
                    child=subprocess.Popen(['timeout','--foreground','--kill-after=30s','1800',*cmd],stdout=lf,stderr=subprocess.STDOUT,env=env,start_new_session=True)
                    cell['pid']=child.pid
                    code=child.wait();child=None
                    stop(monitor);monitor=None
                cell['rc']=code if code>=0 else 128-code;cell['elapsed_seconds']=time.monotonic()-t
                values=[int(l.rsplit(',',1)[1].strip()) for l in samples.read_text().splitlines() if ',' in l]
                cell['nvidia_smi_max_mib']=max(values) if values else None;cell['nvidia_sample_count']=len(values)
                errors=[]
                if cell['rc']!=0: errors.append(f"process rc={cell['rc']}")
                try:
                    q=json.loads(raw.read_text());m=q['memory']
                    for k in ('peak','peak_reset_point','peak_reset_baseline','transient_peak_measured'): cell[k]=m[k]
                    assert q['completed'] is True and q['configured_capacity']==40960
                    assert q['speculation_mode']==mode and q['execution']['stream_forward']['kv_dtype']==kv
                    assert q['ptx_sha256']==hashes['probes.ptx'] and q['model_source']['source_sha256']==hashes['model']
                    assert q['prompt_token_ids']==[int(x) for x in (O/'inputs'/f'{n}.txt').read_text().strip().split(',')]
                    assert len(q['repetitions'])==1 and len(q['repetitions'][0]['generated_token_ids'])==256
                    assert m['transient_peak_measured'] is True and m['peak_reset_point']=='after_weights_loaded'
                    peak=m['peak'];baseline=m['peak_reset_baseline']
                    assert all(peak[k]['high_water_bytes']>=peak[k]['live_bytes'] and peak[k]['high_water_bytes']>=baseline[k]['live_bytes'] for k in CATS)
                    assert sum(peak[k]['live_bytes'] for k in CATS[:-1])==peak['total']['live_bytes']
                    cell['nvidia_gap_mib']=cell['nvidia_smi_max_mib']-peak['total']['high_water_bytes']/1048576
                    cell['total_le_nvidia_max']=cell['nvidia_gap_mib']>=0
                    if not cell['total_le_nvidia_max']:errors.append('total high-water exceeds nvidia-smi sampled max')
                except Exception as e: errors.append(repr(e))
                cell['errors']=errors;cells.append(cell)
                write(O/'raw'/f'{tag}.run.json',cell);summarize()
                if errors: rc=1
                print('DONE',tag,'rc='+str(cell['rc']),'errors='+str(errors),flush=True)
except SystemExit as e: rc=int(e.code or 0)
except BaseException as e:
    rc=2;write(O/'runner-error.json',{'error':repr(e),'traceback':traceback.format_exc()});print(traceback.format_exc(),flush=True)
finally:
    for s in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP): signal.signal(s,signal.SIG_IGN)
    cleanup_errors=[]
    for p in (child,monitor):
        try: stop(p)
        except Exception as e: cleanup_errors.append(repr(e))
    if locked:
        for u,s in initial.items():
            if s=='active':
                try:
                    p=call(['systemctl','--user','start',u])
                    if p.returncode:cleanup_errors.append(u+': '+p.stderr)
                except Exception as e:cleanup_errors.append(repr(e))
    health='000'
    for _ in range(180):
        try: health=call(['curl','-s','-o','/dev/null','-w','%{http_code}','--max-time','2','http://127.0.0.1:1235/health']).stdout
        except Exception: health='000'
        if health=='200':break
        time.sleep(1)
    after={u:state(u) for u in UNITS}
    restored=not cleanup_errors and initial==after and health=='200'
    write(O/'cleanup.json',{'services_before':initial,'services_after':after,'restored':restored,'health_http':health,'errors':cleanup_errors,'owned_processes_stopped':not cleanup_errors})
    summarize()
    workload_rc=rc
    if not restored:rc=99
    write(O/'task-exit.json',{'exit_code':rc,'workload_exit_code':workload_rc,'restored':restored,'cells':len(cells),'started':started,'finished':time.strftime('%FT%T')})
    print('EXIT='+str(rc),flush=True)
sys.exit(rc)
PY
