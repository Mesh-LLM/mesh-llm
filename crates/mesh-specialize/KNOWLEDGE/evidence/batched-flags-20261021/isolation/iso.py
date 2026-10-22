import json, os, subprocess, sys, statistics, math, time
from pathlib import Path
R = Path(sys.argv[1]).resolve(); B = Path(sys.argv[2]).resolve()
OUT = R / 'run'; OUT.mkdir(exist_ok=True)
MODEL = '/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer'
PROMPT = B / 'run' / 'pg19-8k.txt'
FLAGS = ['MESH_SPECIALIZE_MTP_SESSION_REUSE', 'MESH_SPECIALIZE_VERIFY_ATTENTION_MMA',
         'MESH_SPECIALIZE_VERIFY_DOWN_ADD', 'MESH_SPECIALIZE_VERIFY_FP8_SWIGLU']
ARMS = ['off'] + FLAGS
def env(arm):
    e = {k: v for k, v in os.environ.items() if not k.startswith('MESH_SPECIALIZE_')}
    e.update(MESH_SPECIALIZE_EXECUTION='stream', MESH_SPECIALIZE_KV_DTYPE='bf16',
             MESH_SPECIALIZE_SPECULATION='mtp4', CUDA_VISIBLE_DEVICES='0')
    if arm != 'off': e[arm] = 'on'
    return e
def run(name, arm):
    path = OUT / f'{name}.json'
    if not path.exists():
        cmd = [str(B / 'bundle/xtask'), 'specialize', 'qwen-model-bench', '--artifact', MODEL, '--tokens', '@' + str(PROMPT),
               '--output-tokens', '2', '--repetitions', '1', '--ptx', str(B / 'bundle/probes.ptx'), '--device', '0',
               '--output', str(path), '--capacity', '40960']
        with (OUT / f'{name}.log').open('w') as log:
            rc = subprocess.run(['timeout', '900'] + cmd, env=env(arm), stdout=log, stderr=subprocess.STDOUT).returncode
        if rc != 0: return None
    d = json.loads(path.read_text())
    return d['repetitions'][0]['prefill_seconds'] * 1000
res = {a: [] for a in ARMS}
for rep in range(1, 8):
    order = ARMS if rep % 2 else list(reversed(ARMS))
    for arm in order:
        v = run(f'prefill-{arm.removeprefix("MESH_SPECIALIZE_").lower()}-r{rep}', arm)
        res[arm].append(v)
        print(f'{arm} r{rep} prefill_ms={v}', flush=True)
summary = {}
off = res['off']
for arm in FLAGS:
    pairs = [(a, b) for a, b in zip(res[arm], off) if a and b]
    rs = [a / b for a, b in pairs]
    if len(rs) >= 2:
        lr = [math.log(x) for x in rs]; m = statistics.mean(lr); s = statistics.stdev(lr)
        t = {2: 12.7, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57, 7: 2.45}[len(rs)]
        summary[arm] = {'pairs': len(rs), 'median_ratio': statistics.median(rs),
                        'ci95': [math.exp(m - t * s / math.sqrt(len(rs))), math.exp(m + t * s / math.sqrt(len(rs)))],
                        'on_median_ms': statistics.median(a for a, _ in pairs), 'off_median_ms': statistics.median(b for _, b in pairs)}
(OUT / 'isolation.json').write_text(json.dumps({'raw': res, 'summary': summary}, indent=2))
for k, v in summary.items(): print('ISO', k, json.dumps(v), flush=True)
