"""iso.py ROOT OUTNAME KV PROMPT OUTTOKENS ARMSPEC...  (ARMSPEC = label=ENV:VAL,ENV:VAL ; 'off' arm implicit)
Runs 7 alternating-order reps of every arm on the fastest stack for KV and reports per-metric
median ON/OFF ratio with a log-ratio t 95% CI. Metrics: full_request_ms, target_prefill_ms, draft_prefill_ms,
mtp_round_ms, decode_tok_s. Reports are qwen-model-bench JSON; nothing is synthetic."""
import json, os, subprocess, sys, statistics, math
from pathlib import Path
R = Path(sys.argv[1]).resolve(); NAME = sys.argv[2]; KV = sys.argv[3]; PROMPT = sys.argv[4]; NTOK = sys.argv[5]
ARMS = {'off': {}}
BASE_EXTRA = {}
for spec in sys.argv[6:]:
    label, kv = spec.split('=', 1)
    pairs = dict(p.split(':', 1) for p in kv.split(','))
    if label == 'base':
        BASE_EXTRA = pairs  # applied to every arm, including off
    else:
        ARMS[label] = pairs
OUT = R / 'run' / f'iso-{NAME}'; OUT.mkdir(parents=True, exist_ok=True)
MODEL = '/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer'
BASE = {'MESH_SPECIALIZE_EXECUTION': 'stream', 'MESH_SPECIALIZE_KV_DTYPE': KV, 'MESH_SPECIALIZE_SPECULATION': 'mtp4',
        'MESH_SPECIALIZE_MTP_SESSION_REUSE': 'on', 'MESH_SPECIALIZE_VERIFY_DOWN_ADD': 'on',
        'MESH_SPECIALIZE_VERIFY_FP8_SWIGLU': 'on', 'CUDA_VISIBLE_DEVICES': '0'}
if KV == 'fp8': BASE['MESH_SPECIALIZE_KV_FP8_VERIFY_MMA'] = 'on'
BASE.update(BASE_EXTRA)
METRICS = ['full_request_ms', 'target_prefill_ms', 'draft_prefill_ms', 'mtp_round_ms', 'decode_tok_s']
def env(arm):
    e = {k: v for k, v in os.environ.items() if not k.startswith('MESH_SPECIALIZE_')}
    e.update(BASE); e.update(ARMS[arm]); return e
def run(name, arm):
    path = OUT / f'{name}.json'
    if not path.exists():
        cmd = [str(R / 'bundle/xtask'), 'specialize', 'qwen-model-bench', '--artifact', MODEL, '--tokens', '@' + str(R / 'run' / f'{PROMPT}.txt'),
               '--output-tokens', NTOK, '--repetitions', '1', '--ptx', str(R / 'bundle/probes.ptx'), '--device', '0', '--output', str(path)]
        with (OUT / f'{name}.log').open('w') as log:
            rc = subprocess.run(['timeout', '1800'] + cmd, env=env(arm), stdout=log, stderr=subprocess.STDOUT).returncode
        if rc != 0: print(f'ISO_RUNFAIL {name} rc={rc}', flush=True); return None
    rep = json.loads(path.read_text())['repetitions'][0]
    return rep
FIELDS = {'full_request_ms': ('native_request_wall_seconds', 1000), 'target_prefill_ms': ('prefill_seconds', 1000),
          'draft_prefill_ms': ('draft_prefill_seconds', 1000), 'decode_tok_s': ('decode_tokens_per_second', 1)}
def metric(rep, m):
    if rep is None: return None
    if m == 'mtp_round_ms':
        rounds = (rep.get('speculation') or {}).get('rounds')
        return rep['decode_total_seconds'] * 1000 / rounds if rounds else None
    key, scale = FIELDS[m]
    v = rep.get(key)
    return v * scale if isinstance(v, (int, float)) else None
res = {a: [] for a in ARMS}
labels = list(ARMS)
for r in range(1, 8):
    for arm in (labels if r % 2 else labels[::-1]):
        res[arm].append(run(f'{arm}-r{r}', arm))
T = {2: 12.7, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57, 7: 2.45}
summary = {}
for arm in labels[1:]:
    summary[arm] = {}
    for m in METRICS:
        pairs = [(metric(a, m), metric(b, m)) for a, b in zip(res[arm], res['off'])]
        rs = [a / b for a, b in pairs if a and b]
        if len(rs) >= 2:
            lr = [math.log(x) for x in rs]; mu = statistics.mean(lr); sd = statistics.stdev(lr); t = T[len(rs)]
            summary[arm][m] = {'pairs': len(rs), 'median_ratio': statistics.median(rs),
                               'ci95': [math.exp(mu - t * sd / math.sqrt(len(rs))), math.exp(mu + t * sd / math.sqrt(len(rs)))]}
(OUT / 'isolation.json').write_text(json.dumps({'kv': KV, 'prompt': PROMPT, 'base_extra': BASE_EXTRA, 'arms': ARMS, 'summary': summary}, indent=2))
for arm, v in summary.items():
    for m, s in v.items(): print('ISO', NAME, arm, m, round(s['median_ratio'], 4), [round(x, 4) for x in s['ci95']], flush=True)
print('ISO_DONE', NAME, flush=True)
