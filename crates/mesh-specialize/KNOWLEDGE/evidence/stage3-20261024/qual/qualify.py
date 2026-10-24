"""qualify.py ROOT [RESULT_ROOT ...]: pick the qualified flag set from batch-full and iso results; write the final run envs.

A flag qualifies when all of these hold:
  op       its op check passed (run/result.json operator rows, or run/op.rejudged.json)
  select   every selection row for it is ok
  identity EXACT flags: the exact-set identity rows for every kv it applies to are identical
  quality  CHANGED flags: the quality verdict for every kv it applies to is PASS (NLL gate in compare_scores)
  speed    in some iso cell for a kv it applies to, its primary metric is faster with CI support (CI upper
           bound < 1.0), and no iso cell shows that metric slower with CI support (CI lower bound > 1.0)
Primary metric: target_prefill_ms for prefill lanes, mtp_round_ms for round lanes.
Identity and quality are judged on the batched set, so a failing aggregate drops every flag of that
class for that kv; the failure is then traced by isolating flags in a follow-up run.
Writes ROOT/selection-final.json, ROOT/fastest-final.env, ROOT/qualified-fp8-extra-final.env,
ROOT/qualified-bf16-final.env."""
import json
import sys
from typing import Any
from pathlib import Path

R = Path(sys.argv[1]).resolve()
SPEC = json.loads((R / 'flags.json').read_text())
# Result roots, newest first: a flag's rows come from the first root whose flags.json names it.
ROOTS = [Path(p).resolve() for p in sys.argv[2:]] or [R]


def names(root, env):
    return any(f['env'] == env for f in json.loads((root / 'flags.json').read_text())['flags'])


def owner(env, key):
    """Newest root that names the flag and ran the `key` phase."""
    for root in ROOTS:
        path = root / 'run' / 'result.json'
        if names(root, env) and path.exists() and json.loads(path.read_text()).get(key) not in (None, [], 'NOT REQUIRED'):
            return root
    return next((root for root in ROOTS if names(root, env)), ROOTS[-1])


def result(root):
    return json.loads((root / 'run' / 'result.json').read_text())


def selection(root):
    rejudged = root / 'run' / 'selection.rejudged.json'
    return json.loads(rejudged.read_text()) if rejudged.exists() else result(root).get('selection', [])


ROUND = {'MESH_SPECIALIZE_NVFP4_VERIFY_DOWN_V2', 'MESH_SPECIALIZE_GDN_VERIFY_V2',
         'MESH_SPECIALIZE_MTP_DRAFT_FP8_KV', 'MESH_SPECIALIZE_KV_FP8_VERIFY_V2'}
def labels(root):
    if not (root / 'iso-specs.txt').exists():
        return {}
    return {line.split()[0]: dict(a.split('=', 1) for a in line.split()[4:])
            for line in (root / 'iso-specs.txt').read_text().splitlines() if line.strip() and not line.startswith('#')}


def kvs(flag):
    return ['bf16', 'fp8'] if flag['kv'] == 'any' else [flag['kv']]


def iso_cells(env):
    seen = set()
    for root in ROOTS:
        for name, arms in labels(root).items():
            label = next((k for k, v in arms.items() if k not in ('base', 'all') and v == f'{env}:on'), None)
            path = root / 'run' / f'iso-{name}' / 'isolation.json'
            if label and path.exists() and name not in seen:
                seen.add(name)
                yield name, json.loads(path.read_text())['summary'].get(label, {})


def judge(flag) -> dict[str, Any]:
    env = flag['env']
    root = owner(env, 'operator')
    rejudged = root / 'run' / 'op.rejudged.json'
    op_rows = json.loads(rejudged.read_text()) if rejudged.exists() else result(root).get('operator', [])
    op = [r for r in op_rows if r['flag'] == env]
    sel = [r for r in selection(owner(env, 'selection')) if r['flag'] == env]
    checks: dict[str, bool] = {'op': bool(op) and all(r['passed'] for r in op), 'select': bool(sel) and all(r['ok'] for r in sel)}
    if flag['class'] == 'EXACT':
        rows = [r for r in result(owner(env, 'identity')).get('identity', []) if r['set'] == 'exact' and r['kv'] in kvs(flag)]
        checks['identity'] = bool(rows) and all(r['identical'] for r in rows)
    else:
        quality = result(owner(env, 'quality')).get('quality')
        rows = [r for r in quality if r['kv'] in kvs(flag)] if isinstance(quality, list) else []
        checks['quality'] = bool(rows) and all(r['verdict'] == 'PASS' for r in rows)
    metric = 'mtp_round_ms' if env in ROUND else 'target_prefill_ms'
    cells = {name: s.get(metric) for name, s in iso_cells(env) if s.get(metric)}
    checks['speed'] = (any(c['ci95'][1] < 1.0 for c in cells.values())
                       and not any(c['ci95'][0] > 1.0 for c in cells.values()))
    return {'flag': env, 'root': str(root), 'class': flag['class'], 'kv': flag['kv'], 'metric': metric, 'iso': cells,
            'checks': checks, 'qualified': all(checks.values())}


rows = [judge(f) for f in SPEC['flags']]
picked = [r for r in rows if r['qualified']]
fp8_base = ' '.join(f'{k}={v}' for k, v in SPEC['base_env']['fp8'].items())
fp8_new = ' '.join(f"{r['flag']}=on" for r in picked if r['kv'] in ('any', 'fp8'))
bf16_new = ' '.join(f"{r['flag']}=on" for r in picked if r['kv'] in ('any', 'bf16'))
bf16_base = ' '.join(f'{k}={v}' for k, v in SPEC['base_env']['bf16'].items())
# The runner sets SPECULATION itself; R6b (NVFP4_VERIFY_DOWN_V2) refuses to start without VERIFY_DOWN_ADD=on, so the
# qualified mtp4-fp8 stack keeps every other base flag.
fp8_stack = ' '.join(f'{k}={v}' for k, v in SPEC['base_env']['fp8'].items() if k != 'MESH_SPECIALIZE_SPECULATION')
(R / 'fastest-final.env').write_text(' '.join(x for x in (fp8_base, 'MESH_SPECIALIZE_KV_DTYPE=fp8', fp8_new) if x) + '\n')
(R / 'qualified-fp8-extra-final.env').write_text(' '.join(x for x in (fp8_stack, fp8_new) if x) + '\n')
(R / 'qualified-bf16-final.env').write_text(' '.join(x for x in (bf16_base, bf16_new) if x) + '\n')
(R / 'selection-final.json').write_text(json.dumps({'flags': rows, 'qualified': [r['flag'] for r in picked]}, indent=2))
for r in rows:
    checks = r['checks']
    print('SELECT', r['flag'], 'QUALIFIED' if r['qualified'] else 'REJECTED',
          ' '.join(f'{k}={int(v)}' for k, v in checks.items()), flush=True)
print('SELECT_DONE', len(picked), flush=True)
