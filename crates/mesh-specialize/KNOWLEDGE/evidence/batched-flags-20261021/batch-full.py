"""One-window batched qualification of default-off flags (ALL-ON vs ALL-OFF).

Usage: python3 -u batch-full.py ROOT
ROOT holds bundle/{xtask,probes.ptx}, flags.json, stats.py, report_gate*.py,
compare_scores.py. Phases are resumable: a step whose .run.json exists is reused.

flags.json:
{"flags":[{"env":"MESH_SPECIALIZE_X","on":"on","off":"off","class":"EXACT|CHANGED",
  "kv":"bf16|fp8|any","report_key":"x","op_check":["subcmd", "--arg", ...] | null}],
 "ninfer_bf16_report": path|null, "ninfer_fp8_report": path|null}
"""
import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

R = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(R))
OUT = R / 'run'
MODEL = '/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer'
MODEL_SHA = '74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82'
PTX = str(R / 'bundle/probes.ptx')
XTASK = str(R / 'bundle/xtask')
WORK = Path('/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927')
UNITS = ['ninfer-qwen38.service', 'battlecity-comfy.service']
SPEC = json.loads((R / 'flags.json').read_text())
FLAGS = SPEC['flags']
PHASES = set((os.environ.get('PHASES') or 'op,selection,identity,quality,perf,profile').split(','))
REPS = int(os.environ.get('REPS', '7'))
PERF_CELLS = [c.split(':') for c in (os.environ.get('PERF_CELLS') or
    'mtp4:bf16:pg19-512:512 mtp4:bf16:pg19-8k:8192 mtp4:bf16:wiki-32k:32767 '
    'mtp4:fp8:pg19-512:512 mtp4:fp8:pg19-8k:8192 mtp4:fp8:wiki-32k:32767 '
    'off:bf16:pg19-512:512').split()]
OUT.mkdir(exist_ok=True)


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def state(unit):
    return subprocess.run(['systemctl', '--user', 'is-active', unit], capture_output=True, text=True).stdout.strip()


def flags_for(kv, arm, only=None):
    env = {}
    for flag in FLAGS:
        if flag['kv'] not in ('any', kv):
            continue
        if only is not None and flag['env'] not in only:
            continue
        env[flag['env']] = flag[arm]
    return env


def environment(kv, arm, mode, extra=None, only=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith('MESH_SPECIALIZE_')}
    env.update(MESH_SPECIALIZE_EXECUTION='stream', MESH_SPECIALIZE_KV_DTYPE=kv, CUDA_VISIBLE_DEVICES='0')
    if mode:
        env['MESH_SPECIALIZE_SPECULATION'] = mode
    env.update(flags_for(kv, arm, only))
    env.update(extra or {})
    return env


def execute(command, path, env, timeout=3600):
    run = path.with_suffix('.run.json')
    if run.exists():
        return json.loads(run.read_text())['rc']
    print('RUN ' + path.name, flush=True)
    started = time.time()
    with path.with_suffix('.log').open('w') as log:
        try:
            rc = subprocess.run(['timeout', '--kill-after=30s', str(timeout)] + command, env=env,
                                stdout=log, stderr=subprocess.STDOUT).returncode
        except OSError as error:
            log.write(repr(error))
            rc = 127
    write(run, {'command': command, 'rc': rc, 'seconds': time.time() - started,
                'env': {k: v for k, v in env.items() if k.startswith('MESH_SPECIALIZE_')}})
    return rc


def load(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def bench(name, prompt, kv, arm, mode, count=256, reps=1, extra=None, only=None):
    path = OUT / f'{name}.json'
    command = [XTASK, 'specialize', 'qwen-model-bench', '--artifact', MODEL, '--tokens',
               '@' + str(OUT / f'{prompt}.txt'), '--output-tokens', str(count), '--repetitions', str(reps),
               '--ptx', PTX, '--device', '0', '--output', str(path), '--capacity', '40960']
    rc = execute(command, path, environment(kv, arm, mode, extra, only))
    return rc, load(path), path


def find(value, key):
    if isinstance(value, dict):
        if key in value:
            yield value[key]
        for child in value.values():
            yield from find(child, key)
    elif isinstance(value, list):
        for child in value:
            yield from find(child, key)


def dispatched(report, key):
    for node in find(report, key):
        if isinstance(node, dict) and node.get('selected') and any(
                isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0
                for k, v in node.items() if 'count' in k or k.endswith('requests') or k == 'dispatches'):
            return True
    return False


def ids(report):
    return [rep.get('generated_token_ids', []) for rep in report.get('repetitions', [])]


def first_divergence(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def phase_op(result):
    rows = []
    for flag in FLAGS:
        if not flag.get('op_check'):
            continue
        name = 'op-' + flag['env'].removeprefix('MESH_SPECIALIZE_').lower()
        path = OUT / f'{name}.json'
        command = [XTASK, 'specialize'] + flag['op_check'] + ['--ptx', PTX, '--device', '0', '--output', str(path)]
        rc = execute(command, path, environment('bf16', 'off', None), timeout=1800)
        report = load(path)
        passed = rc == 0 and report.get('passed', report.get('all_passed')) is True
        rows.append({'flag': flag['env'], 'rc': rc, 'passed': passed, 'output': str(path)})
    result['operator'] = rows
    write(OUT / 'operator.json', rows)
    return all(row['passed'] for row in rows)


def phase_selection(result):
    rows = []
    for kv in ('bf16', 'fp8'):
        for arm in ('off', 'on'):
            rc, report, _ = bench(f'selection-{kv}-{arm}', 'pg19-8k', kv, arm, 'mtp4', reps=2)
            for flag in FLAGS:
                if flag['kv'] not in ('any', kv):
                    continue
                hit = dispatched(report, flag['report_key'])
                rows.append({'kv': kv, 'arm': arm, 'flag': flag['env'], 'rc': rc, 'dispatched': hit,
                             'ok': rc == 0 and hit == (arm == 'on')})
    result['selection'] = rows
    write(OUT / 'selection.json', rows)
    return all(row['ok'] for row in rows)


def phase_identity(result):
    exact = {f['env'] for f in FLAGS if f['class'] == 'EXACT'}
    rows = []
    for kv in ('bf16', 'fp8'):
        for mode in ('mtp1', 'mtp4'):
            for prompt in ('pg19-512', 'pg19-8k', 'wiki-32k'):
                for label, only in (('exact', exact), ('all', None)):
                    if label == 'exact' and not exact:
                        continue
                    reports = {arm: bench(f'identity-{label}-{kv}-{mode}-{prompt}-{arm}', prompt, kv, arm, mode, reps=2,
                                          only=only)[1] for arm in ('off', 'on')}
                    off, on = ids(reports['off']), ids(reports['on'])
                    stable = len(on) == 2 and on[0] == on[1] and len(off) == 2 and off[0] == off[1]
                    divs = [first_divergence(off[0], rep) for rep in on] if off and on else [-1]
                    div = next((d for d in divs if d is not None), None)
                    rows.append({'set': label, 'kv': kv, 'mode': mode, 'prompt': prompt,
                                 'first_divergence': div, 'per_repetition_divergence': divs,
                                 'repeat_stable': stable,
                                 'identical': div is None and stable and len(on[0]) == 256})
                    write(OUT / 'identity.json', rows)
    result['identity'] = rows
    return all(r['identical'] for r in rows if r['set'] == 'exact')


def score(name, kv, arm, mode):
    dest = OUT / f'score-{name}'
    command = [XTASK, 'specialize', 'qwen-model-score', '--artifact', MODEL, '--streams',
               str(WORK / 'ppl-slice-streams.json'), '--context', '512', '--stride', '256',
               '--ptx', PTX, '--device', '0', '--output', str(dest)]
    rc = execute(command, dest.with_suffix('.json'),
                 environment(kv, arm, None, {'MESH_SPECIALIZE_SCORE_MODE': mode,
                                             'MESH_SPECIALIZE_SCORE_LOGITS_HASH': 'on'}), timeout=7200)
    return rc, dest


def phase_quality(result):
    changed = [f for f in FLAGS if f['class'] == 'CHANGED']
    if not changed:
        result['quality'] = 'NOT REQUIRED'
        return True
    rows = []
    arms = [('bf16', 'verify'), ('fp8', 'verify')]
    for kv, mode in arms:
        if not any(f['kv'] in ('any', kv) for f in changed):
            continue
        rc_ctl, ctl = score(f'{kv}-{mode}-off', kv, 'off', mode)
        rc_on, on = score(f'{kv}-{mode}-on', kv, 'on', mode)
        rc_rep, rep = score(f'{kv}-{mode}-on-rep', kv, 'on', mode)
        cmp_out = OUT / f'cmp-{kv}-{mode}.json'
        command = ['python3', str(R / 'compare_scores.py'), '--control', str(ctl), '--candidate', str(on),
                   '--repeat', str(rep), '--output', str(cmp_out)]
        ninfer = SPEC.get(f'ninfer_{kv}_report')
        if ninfer:
            command += ['--ninfer', str(R / ninfer)]
        if mode == 'decode':
            command.append('--decode-only')
        rc_cmp = execute(command, cmp_out.with_name(cmp_out.stem + '-cmd.json'), dict(os.environ), timeout=1800)
        verdict = load(cmp_out).get('verdict')
        rows.append({'kv': kv, 'mode': mode, 'rc': [rc_ctl, rc_on, rc_rep, rc_cmp], 'verdict': verdict,
                     'output': str(cmp_out)})
        write(OUT / 'quality.json', rows)
    result['quality'] = rows
    return all(r['verdict'] == 'PASS' for r in rows)


def phase_perf(result, stats):
    samples = OUT / 'samples.jsonl'
    cells = [f'{m if m != "off" else "mtp0"}-{kv},in={n}' for m, kv, _, n in PERF_CELLS]
    (OUT / 'cells.txt').write_text('\n'.join(cells) + '\n')
    done = set()
    if samples.exists():
        done = {(s['cell'], s['rep'], s['side']) for s in map(json.loads, samples.read_text().splitlines())}
    for rep in range(1, REPS + 1):
        order = ['off', 'on'] if rep % 2 else ['on', 'off']
        for (mode, kv, prompt, count), cell in zip(PERF_CELLS, cells):
            for position, arm in enumerate(order, 1):
                side = 'ours' if arm == 'on' else 'ninfer'  # stats 'ours'=candidate, 'ninfer'=control
                if (cell, rep, side) in done:
                    continue
                spec = None if mode == 'off' else mode
                extra = {'MESH_SPECIALIZE_SPECULATION': 'off'} if mode == 'off' else None
                code, report, path = bench(f'perf-{mode}-{kv}-{count}-r{rep}-{arm}', prompt, kv, arm, spec, extra=extra)
                metrics, info, reasons = stats.ours_metrics(report, 'model') if report and code == 0 else ({}, {}, [f'exit {code}'])
                if report.get('prompt_tokens') != int(count):
                    reasons.append('prompt count mismatch')
                if info.get('kv_dtype') not in (None, kv):
                    reasons.append('kv mismatch')
                sample = {'schema': 'matched-sample-v1', 'side': side, 'cell': cell, 'kv': kv,
                          'mode': mode if mode != 'off' else 'mtp0', 'input_tokens': int(count), 'rep': rep,
                          'order': 'AB' if rep % 2 else 'BA', 'position': position,
                          'status': 'ok' if code == 0 else 'failed', 'valid': not reasons, 'reasons': reasons,
                          'metrics': {k: metrics.get(k) for k in stats.METRICS}, 'info': info, 'env': f'ALL={arm}',
                          'source': {'report': str(path), 'rc': code}}
                with samples.open('a') as handle:
                    handle.write(json.dumps(sample) + '\n')
    subprocess.run(['python3', str(R / 'stats.py'), 'report', '--jsonl', str(samples), '--expect-cells',
                    str(OUT / 'cells.txt'), '--out-md', str(OUT / 'report.md'), '--out-json', str(OUT / 'report.json')],
                   check=True)
    gate_rc = subprocess.run(['python3', str(R / 'report_gate.py'), '--report', str(OUT / 'report.json'), '--samples',
                              str(samples), '--expect-cells', str(OUT / 'cells.txt'), '--required-pairs', str(REPS),
                              '--out', str(OUT / 'gate.json')]).returncode
    result['performance'] = {'gate_rc': gate_rc, 'gate': load(OUT / 'gate.json')}
    return gate_rc == 0


def phase_profile(result):
    rows = []
    for prompt, count in (('pg19-8k', 8192), ('wiki-32k', 32767)):
        for rep in (1, 2):
            rc, report, path = bench(f'profile-prefill-{count}-r{rep}', prompt, 'bf16', 'off', None, count=1,
                                     extra={'MESH_SPECIALIZE_SPECULATION': 'off',
                                            'MESH_SPECIALIZE_STREAM_PROFILE': 'prefill',
                                            'MESH_SPECIALIZE_DECODE_GRAPH': 'off'})
            rows.append({'prompt': prompt, 'rep': rep, 'rc': rc, 'output': str(path)})
    result['profile'] = rows
    write(OUT / 'profile.json', rows)
    return all(row['rc'] == 0 for row in rows)


def prepare_inputs():
    sha = hashlib.sha256()
    with open(MODEL, 'rb') as handle:
        for block in iter(lambda: handle.read(16 * 1024 * 1024), b''):
            sha.update(block)
    if sha.hexdigest() != MODEL_SHA:
        raise RuntimeError('model hash mismatch')
    prompts = json.loads((WORK / 'matched-prompts.json').read_text())['prompts']
    for p in prompts:
        if p['name'] in ('pg19-512', 'pg19-8k', 'wiki-32k'):
            (OUT / f"{p['name']}.txt").write_text(','.join(map(str, p['tokens'])))


def main():
    before = {unit: state(unit) for unit in UNITS}
    write(OUT / 'service-before.json', before)
    outcomes: dict[str, bool] = {}
    result: dict[str, Any] = {'promotion': False, 'flags': FLAGS, 'phases': sorted(PHASES), 'outcomes': outcomes}
    rc = 1

    def interrupted(signum, frame):
        raise RuntimeError(f'signal {signum}')

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        for unit, initial in before.items():
            if initial == 'active':
                subprocess.run(['systemctl', '--user', 'stop', unit], check=True)
        prepare_inputs()
        spec = importlib.util.spec_from_file_location('stats', R / 'stats.py')
        if spec is None or spec.loader is None:
            raise RuntimeError('cannot load stats.py')
        stats = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(stats)
        steps = [('op', phase_op), ('selection', phase_selection), ('identity', phase_identity),
                 ('quality', phase_quality), ('perf', lambda r: phase_perf(r, stats)), ('profile', phase_profile)]
        for name, fn in steps:
            if name in PHASES:
                print(f'PHASE {name}', flush=True)
                outcomes[name] = fn(result)
                write(OUT / 'result.json', result)
        rc = 0 if all(outcomes.values()) else 2
    except BaseException as error:  # noqa: BLE001 - record and restore services
        result['error'] = repr(error)
        import traceback
        traceback.print_exc()
    finally:
        restores = {unit: subprocess.run(['systemctl', '--user', 'start', unit]).returncode
                    for unit, initial in before.items() if initial == 'active'}
        health = 0
        for _ in range(180):
            try:
                with urllib.request.urlopen('http://127.0.0.1:1235/health', timeout=3) as response:
                    health = response.status
            except Exception:  # noqa: BLE001
                health = 0
            if health == 200 or before['ninfer-qwen38.service'] != 'active':
                break
            time.sleep(2)
        after = {unit: state(unit) for unit in UNITS}
        restored = all(after[u] == before[u] for u in UNITS) and all(c == 0 for c in restores.values())
        cleanup = {'before': before, 'after': after, 'restore_rc': restores, 'restored': restored, 'health_code': health}
        write(OUT / 'cleanup.json', cleanup)
        if not restored or (before['ninfer-qwen38.service'] == 'active' and health != 200):
            rc = 99
        result['cleanup'] = cleanup
        write(OUT / 'result.json', result)
        write(R / 'task-exit.json', {'rc': rc, 'cleanup_restored': restored, 'health_code': health})
        print(f'EXIT={rc}', flush=True)
    sys.exit(rc)


if __name__ == '__main__':
    main()
