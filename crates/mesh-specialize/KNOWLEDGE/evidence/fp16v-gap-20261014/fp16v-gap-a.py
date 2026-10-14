import collections
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import sqlite3
import statistics
import subprocess
import sys
import time
import urllib.request

V = Path('/home/ndizazzo/dev/mesh/worktrees/item23-score-b-20261014.8CfYnT')
O = V / 'fp16v-gap-a'
N = Path('/home/ndizazzo/dev/oss/ninfer')
NSYS = '/opt/cuda-12.8/nsight-systems-2024.6.2/bin/nsys'
NCU = '/opt/cuda-12.8/bin/ncu'
MODEL = '/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer'
PROMPTS = Path('/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927/matched-prompts.json')
child = None

def write(name, data):
    (O / name).write_text(json.dumps(data, indent=2) + '\n')

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''):
            h.update(b)
    return h.hexdigest()

def stop():
    global child
    if child is not None and child.poll() is None:
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=40)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
    child = None

def interrupted(sig, frame):
    raise SystemExit(128 + sig)

def run(tag, argv, env=None, allow=False, timeout=1800):
    global child
    print('RUN', tag, time.strftime('%FT%T%z'), flush=True)
    write(tag + '.argv.json', argv)
    with (O / (tag + '.log')).open('w') as f:
        child = subprocess.Popen(argv, stdout=f, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            rc = child.wait(timeout=timeout)
        finally:
            stop()
    write(tag + '.exit.json', {'exit_code': rc})
    print('DONE', tag, 'rc', rc, flush=True)
    if rc and not allow:
        raise RuntimeError(f'{tag} rc={rc}; see {tag}.log')
    return rc

def serve_trial(tag):
    # This wrapper runs under nsys so its server descendant is traced. Clean
    # server termination lets nsys finish its report without killing nsys.
    port = 18236
    args = [str(N/'build/apps/ninfer-serve'), MODEL, '--host', '127.0.0.1', '--port', str(port),
            '--model-id', 'fp16v-gap', '--device', '0', '--greedy', '--no-thinking',
            '--max-context', '40960', '--kv-capacity', '40960', '--no-prefix-reuse',
            '--prefill-chunk', '2048', '--max-concurrency', '1', '--kv-dtype', 'bf16',
            '--default-max-tokens', '2', '--request-log-jsonl', str(O/(tag+'-requests.jsonl'))]
    write(tag+'-server.argv.json', args)
    process = None
    def halt(sig, frame):
        raise SystemExit(128+sig)
    for sig in [signal.SIGTERM, signal.SIGINT, signal.SIGHUP]:
        signal.signal(sig, halt)
    try:
        with (O/(tag+'-server.log')).open('w') as f:
            process = subprocess.Popen(args, stdout=f, stderr=subprocess.STDOUT)
            for _ in range(300):
                if process.poll() is not None:
                    raise RuntimeError('NInfer exited before ready')
                try:
                    with urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2) as r:
                        if r.status == 200:
                            break
                except Exception:
                    time.sleep(1)
            else:
                raise RuntimeError('NInfer readiness timeout')
            p = json.loads(PROMPTS.read_text())
            p = next(a for a in p['prompts'] if a['name'] == 'wiki-32k')
            for request in [1, 2]:
                body = {'model': 'fp16v-gap', 'messages': [{'role': 'user', 'content': p['user_text']}],
                        'max_tokens': 2, 'stream': False, 'temperature': 0,
                        'presence_penalty': 0, 'frequency_penalty': 0}
                req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',
                        json.dumps(body).encode(), {'Content-Type': 'application/json'})
                with urllib.request.urlopen(req, timeout=600) as r:
                    reply = json.load(r)
                write(f'{tag}-request{request}.json', reply)
                assert reply['usage']['prompt_tokens'] == 32767, reply['usage']
                print('REQUEST', tag, request, reply['usage'], flush=True)
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

def kernels(tag):
    db = O/(tag+'.sqlite')
    run(tag+'-export', [NSYS, 'export', '--type=sqlite', '--output='+str(db), str(O/(tag+'.nsys-rep'))])
    with sqlite3.connect(db) as c:
        cols = [r[1] for r in c.execute('pragma table_info(CUPTI_ACTIVITY_KIND_KERNEL)')]
        field = 'demangledName' if 'demangledName' in cols else 'shortName'
        rs = c.execute(f'SELECT s.value,k.start,k.end,k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.{field}=s.id ORDER BY k.start').fetchall()
    grouped = collections.defaultdict(list)
    for name, start, end, *shape in rs:
        if (tag.startswith('ours') and name.startswith('attention_prompt')) or (tag.startswith('ninfer') and 'bf16_kv_tiled_mma_kernel' in name):
            grouped[name].append({'start_ns':start, 'duration_us':(end-start)/1000, 'grid':shape[:3], 'block':shape[3:]})
    write(tag+'-attention-all.json', grouped)
    return grouped

def main():
    expected = {'xtask':'16dc5aad3df36bb8e37965ea1e24f9cc4e975622010e91690f85a0f0a489c918',
                'probes.ptx':'f1b02ffbf069f8e6696f0c32bad4cd5e8a426f88027c0f2df8fded0e78646330'}
    actual = {n:sha(V/'bundle'/n) for n in expected}
    assert actual == expected, actual
    head = (N/'.git/HEAD').read_text().strip()
    pin = (N/'.git'/head[5:]).read_text().strip() if head.startswith('ref: ') else head
    assert pin == 'd44ab58408aa389728cd8b1ee50179527e1f3e0d', pin
    available = int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024
    assert available >= 30*1024**3, available
    write('verification.json', {'bundle_sha256':actual, 'ninfer_head':pin, 'ninfer_binary_sha256':sha(N/'build/apps/ninfer-serve'), 'mem_available_bytes':available, 'prompts_sha256':sha(PROMPTS)})
    for _ in range(30):
        gpu = subprocess.run(['nvidia-smi','-i','0','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader'], capture_output=True,text=True,check=True).stdout
        (O/'gpu0-exclusive.csv').write_text(gpu)
        if not gpu.strip():
            break
        time.sleep(1)
    else:
        raise RuntimeError('Another GPU0 compute process remains; refusing to run')
    (O/'device.csv').write_text(subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=index,name,uuid,driver_version,clocks.sm,clocks.mem','--format=csv'],text=True))
    prompt = next(a for a in json.loads(PROMPTS.read_text())['prompts'] if a['name']=='wiki-32k')
    assert len(prompt['tokens']) == 32767
    tokens = O/'wiki-32k.txt'
    tokens.write_text(','.join(map(str,prompt['tokens']))+'\n')
    write('input.json', {'tokens':32767,'path':str(tokens),'sha256':sha(tokens),'ids_sha256':hashlib.sha256(b''.join(t.to_bytes(4,'little') for t in prompt['tokens'])).hexdigest(),'ninfer_input':'same user_text and no-thinking template; usage.prompt_tokens asserted 32767'})
    env = {k:v for k,v in os.environ.items() if not k.startswith('MESH_SPECIALIZE_')}
    env.update(CUDA_VISIBLE_DEVICES='0',MESH_SPECIALIZE_SPECULATION='off',MESH_SPECIALIZE_KV_DTYPE='bf16')
    def bench(tag):
        return [str(V/'bundle/xtask'),'specialize','qwen-model-bench','--artifact',MODEL,'--tokens','@'+str(tokens),'--output-tokens','2','--repetitions','1','--ptx',str(V/'bundle/probes.ptx'),'--device','0','--output',str(O/(tag+'-model.json')),'--capacity','40960']
    samples = {'ours':[], 'ninfer':[]}
    for rep in range(1,4):
        for side in (['ours','ninfer'] if rep % 2 else ['ninfer','ours']):
            tag=f'{side}-rep{rep}'
            cmd=bench(tag) if side=='ours' else [sys.executable,str(V/'fp16v-gap-a.py'),'serve',tag]
            profile=[NSYS,'profile','--trace=cuda','--sample=none','--cpuctxsw=none','--output='+str(O/tag)]
            run(tag,profile+cmd,env)
            grouped=kernels(tag)
            if side=='ours':
                target=grouped
            else:
                target={k:v for k,v in grouped.items() if 'bf16_kv_tiled_mma_kernel' in k}
            assert target, f'No prompt attention identified in {tag}: {list(grouped)}'
            retained={}
            for name, rows in target.items():
                assert len(rows)%2 == 0, (name,len(rows))
                retained[name]=rows[len(rows)//2:]
            write(tag+'-warm-attention.json',retained)
            samples[side].append(retained)
    write('warm-samples.json',samples)
    summaries=[]
    flat={}
    for side,reps in samples.items():
        names=sorted(set().union(*(set(r) for r in reps)))
        flat[side]=[a for rep in reps for rows in rep.values() for a in rows]
        for name in names:
            proc=[r.get(name,[]) for r in reps]
            med=[statistics.median(a['duration_us'] for a in rs) for rs in proc]
            summaries.append({'side':side,'kernel_name':name,'launches':sum(map(len,proc)), 'median_us':statistics.median(med),'process_median_us':med,'pooled_median_us':statistics.median(a['duration_us'] for rs in proc for a in rs)})
    write('kernel-summary.json',summaries)
    shape=lambda rows:collections.Counter(tuple(r['grid']+r['block']) for r in rows)
    assert len(flat['ours'])==len(flat['ninfer']), {k:len(v) for k,v in flat.items()}
    write('shape-comparison.json',{s:[{'shape':list(k),'launches':v} for k,v in shape(rows).items()] for s,rows in flat.items()})
    # Different CTA layouts are legitimate implementations; report them, don't
    # silently pair by grid. Each side must have the same per-request launch count.
    assert len(summaries)==2, summaries
    ours=next(r for r in summaries if r['side']=='ours')
    other=next(r for r in summaries if r['side']=='ninfer')
    ratio=ours['median_us']/other['median_us']
    for r in summaries:r['ours_over_ninfer']=ratio
    warm_count=len(next(iter(samples['ours'][0].values())))
    # Skip all first-pass kernels and all but the last four of the timed pass.
    skip=warm_count*2-4
    args=[NCU,'--devices','0','--kernel-name','regex:^'+re.escape(ours['kernel_name'])+'$','--launch-skip',str(skip),'--launch-count','4','--section','SourceCounters','--section','WarpStateStats','--section','InstructionStats','--cache-control','none','--clock-control','none','--export',str(O/'ours-late-ncu')]+bench('ours-ncu')
    rc=run('ours-late-ncu',args,env,allow=True,timeout=1800)
    log=(O/'ours-late-ncu.log').read_text()
    conversion={'status':'COLLECTED_NEEDS_ATTRIBUTION' if rc==0 else 'UNAVAILABLE','ncu_exit_code':rc,'instruction_share_pct':None,'stall_sample_share_pct':None,'elapsed_time_share_pct':None,'method':'Per-PC executed SASS instruction counters and sampled warp-stall counters on last four attention launches of timed 32767-token prompt. V-load/conversion PCs must be identified by register/data-flow provenance, not opcode alone. These counter fractions are not elapsed-time fractions.','launch_skip':skip,'launch_count':4}
    if rc:
        conversion['reason']='ERR_NVGPUCTRPERM' if 'ERR_NVGPUCTRPERM' in log else log[-6000:]
    else:
        for page in ['source','raw']:
            cmd=[NCU,'--import',str(O/'ours-late-ncu.ncu-rep'),'--page',page,'--csv']
            if page=='source':cmd+=['--print-source','sass']
            run('ncu-'+page,cmd,env)
    source=[]
    for p in (N/'src/ops/softmax_attention').rglob('*'):
        if p.is_file() and p.suffix in ['.h','.hpp','.cuh','.cu','.cpp']:
            lines=p.read_text().splitlines()
            for i,l in enumerate(lines):
                if any(s in l for s in ['__half','cvt','V_cache','v_cache','half2']):
                    source.append({'file':str(p),'line':i+1,'text':l})
    write('ninfer-v-source.json',source)
    verdict='gap > 5%' if ratio>1.05 else 'ours faster' if ratio<0.95 else 'parity'
    result={'status':'MEASURED','rows':summaries,'ours_over_ninfer':ratio,'verdict':verdict,'recommendation':'proceed with a dual-V prompt-only opt-in experiment' if ratio>1.05 else 'drop item 2','conversion':conversion,'method':'Three fresh full-model processes per side, alternating AB/BA. Ours built-in full-prompt warmup excluded; NInfer receives identical wiki-32k twice and only second-request prompt attention retained. Median of three process per-launch medians, CUDA GPU activity durations from nsys, 2048-row chunks, capacity 40960, BF16 KV, speculation off, GPU0 only.','limitations':['Median spans growing attention contexts; launch-by-chunk data retained.','NInfer prompt-token count checked at 32767; token IDs originate from matched no-thinking tokenizer/template fixture.','NInfer HEAD pin read directly without git operations; binary SHA recorded, no rebuild performed.','SASS instruction and stall-sample fractions do not measure a causal elapsed-time percentage.'],'source_evidence':'ninfer-v-source.json'}
    write('gap.json',result)
    md=['# FP16 V prompt-attention gap','',result['method'],'','| Side | Kernel name | Launches | Median us | ours/NInfer |','|---|---|---:|---:|---:|']
    for r in summaries:md.append(f"| {r['side']} | `{r['kernel_name']}` | {r['launches']} | {r['median_us']:.3f} | {ratio:.5f} |")
    md+=['',f'Verdict: {verdict}.',f"Recommendation: {result['recommendation']}.",'',f"Conversion instruction share: {conversion['instruction_share_pct']}. Stall-sample share: {conversion['stall_sample_share_pct']}.",f"NCU status: {conversion['status']}; rc={rc}. {conversion.get('reason','')}",conversion['method'],'','## Limits']+['- '+s for s in result['limitations']]
    (O/'gap.md').write_text('\n'.join(md)+'\n')
    inventory=[]
    for p in O.iterdir():
        if p.suffix in ['.nsys-rep','.ncu-rep','.sqlite']:
            inventory.append({'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)})
    write('raw-reports.json',inventory)
    print('\n'.join(md),flush=True)

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='serve':
        serve_trial(sys.argv[2])
    else:
        for sig in [signal.SIGTERM,signal.SIGINT,signal.SIGHUP]:signal.signal(sig,interrupted)
        try:
            main()
        except BaseException as e:
            write('runner-error.json',{'error':repr(e)})
            raise
        finally:
            stop()
