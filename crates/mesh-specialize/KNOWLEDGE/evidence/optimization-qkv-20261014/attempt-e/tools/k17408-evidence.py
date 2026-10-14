import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

R = Path(__file__).resolve().parent.parent
OUT = R
WORK = Path('/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927')
sys.path.insert(0, str(R / 'tools'))
import stats

def load(p):
    return json.loads(Path(p).read_text())

def write(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

mapping = {'ninfer': {'role': 'OFF baseline', 'MESH_SPECIALIZE_FP8_PREFILL_TRIPLE': 'off'},
           'ours': {'role': 'ON candidate', 'MESH_SPECIALIZE_FP8_PREFILL_TRIPLE': 'on'}}
action = sys.argv[1]
if action == 'init':
    expected = ['3b13643ada2d9292f8cd7f31e71017d77b7e77111a6a813a891416cdc52f90b0',
                '08010b9033568d97007670079f54004d74c0f842e8970ddab6a9ce64d49378eb']
    files = [R / 'bundle/xtask', R / 'bundle/probes.ptx']
    actual = [sha(p) for p in files]
    write('hash-preflight.json', {'expected': expected, 'actual': actual})
    if actual != expected:
        raise SystemExit('ABORT: xtask/PTX SHA256 mismatch')
    model = Path('/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer')
    model_sha = sha(model)
    if model_sha != stats.EXPECTED_MODEL_SHA:
        raise SystemExit('ABORT: unexpected model SHA256')
    stats.cmd_tokens(SimpleNamespace(matched=str(WORK / 'matched-prompts.json'), work_dir=str(WORK),
                                    out_dir=str(OUT / 'inputs'), targets='pg19-512:512 wiki-2k:2048'))
    if any(x['derived'] for x in load(OUT / 'inputs/inputs.json')):
        raise SystemExit('ABORT: inputs are not exact matched prompts')
    write('manifest.json', {'schema': 'k17408-pairs-v1', 'comparison': 'same mesh-specialize binary OFF vs ON, NOT an NInfer comparison',
        'side_mapping': mapping, 'xtask': str(files[0]), 'xtask_sha256': actual[0],
        'ptx': str(files[1]), 'ptx_sha256': actual[1], 'model': str(model), 'model_sha256': model_sha,
        'streams': str(WORK / 'ppl-slice-streams.json'), 'streams_sha256': sha(WORK / 'ppl-slice-streams.json'),
        'prompts_sha256': sha(WORK / 'matched-prompts.json'), 'inputs': load(OUT / 'inputs/inputs.json'),
        'tools_sha256': {p.name: sha(p) for p in sorted((R / 'k17408-tools-b').glob('*')) if p.is_file()},
        'context': 512, 'stride': 256, 'reps': 7, 'output_tokens': 256, 'device': 0,
        'order': 'odd reps OFF then ON; even reps ON then OFF and reverse all cells',
        'environment_policy': 'clear every MESH_SPECIALIZE_* before each child; only requested score/bench vars set',
        'capacity': 'bench default, paired same input/output/mode', 'cells': []})
elif action == 'score':
    result = {'bit_identical': False, 'streams': [], 'failures': []}
    try:
        reports = {s: load(OUT / f'score-{s}/manifest.json') for s in ('off', 'on')}
        for s, q in reports.items():
            assert q['all_passed'] is True, f'{s}: all_passed false'
            assert load(OUT / f'score-{s}.run.json')['rc'] == 0, f'{s}: command failed'
        by_side = {s: {x['id']: x for x in q['streams']} for s, q in reports.items()}
        assert set(by_side['off']) == set(by_side['on']) and by_side['off'], 'stream sets mismatch'
        for ident, a in by_side['off'].items():
            b = by_side['on'][ident]
            ha, hb = a['full_logits_sha256'], b['full_logits_sha256']
            assert ha and hb, 'missing logits hash'
            na, nb = a['mean_nll'], b['mean_nll']
            result['streams'].append({'id': ident, 'off_hash': ha, 'on_hash': hb, 'hash_equal': ha == hb,
                'off_nll': na, 'on_nll': nb, 'delta_nll': nb - na,
                'off_ppl': math.exp(na), 'on_ppl': math.exp(nb), 'delta_ppl': math.exp(nb) - math.exp(na),
                'off_scored_tokens': a.get('scored_tokens'), 'on_scored_tokens': b.get('scored_tokens')})
        result['overall'] = {s: q['overall'] for s, q in reports.items()}
        result['bit_identical'] = all(x['hash_equal'] and x['delta_nll'] == 0 and
            x['off_scored_tokens'] == x['on_scored_tokens'] for x in result['streams'])
    except Exception as e:
        result['failures'].append(str(e))
    write('score-compare.json', result)
    print(json.dumps(result), flush=True)
elif action == 'design':
    previous = R / 'pairs-a'
    score = load(previous / 'score-compare.json')
    assert score['bit_identical'] is True and not score['failures'], 'prior score did not pass'
    prior_manifest = load(previous / 'manifest.json')
    current = load(OUT / 'manifest.json')
    for key in ('xtask_sha256', 'ptx_sha256', 'model_sha256', 'streams_sha256', 'prompts_sha256'):
        assert current[key] == prior_manifest[key], f'prior score provenance mismatch: {key}'
    for name in ('pg19-512.txt', 'wiki-2k.txt'):
        assert sha(OUT / 'inputs' / name) == sha(previous / 'inputs' / name), f'input mismatch: {name}'
    write('score-compare.json', score)
    write('score-reuse.json', {'source': str(previous / 'score-compare.json'),
                             'sha256': sha(previous / 'score-compare.json'), 'part_a_skipped': True})
    cells = ['mtp0-bf16,in=512', 'mtp0-bf16,in=2048', 'mtp4-bf16,in=512']
    (OUT / 'cells.txt').write_text('\n'.join(cells) + '\n')
    design = {'part_a_skipped': True, 'pilot_skipped': True,
              'reason': 'requested pairs-b cells; passed bit-identical score reused read-only',
              'cells': cells, 'runs': len(cells) * 14}
    write('design.json', design)
    m = load(OUT / 'manifest.json'); m.update(cells=cells, design=design); write('manifest.json', m)
    print(json.dumps(design), flush=True)
elif action == 'sample':
    side, cfg, n, rep, order, pos, tag = sys.argv[2:]
    receipt = load(OUT / f'{tag}.run.json')
    args = SimpleNamespace(cell=f'{cfg},in={n}', input_tokens=int(n), rep=int(rep), kv='bf16', mode=cfg.split('-')[0],
        order=order, position=int(pos), env=json.dumps(receipt['environment']), report=str(OUT / f'{tag}.json'),
        rc=receipt['rc'], kind='model', unsupported=None, expect_kv='bf16', expect_capacity=40960, mem_log=None,
        out=str(OUT / f'{tag}.sample.jsonl'))
    try:
        stats.cmd_sample_ours(args)
        sample = json.loads(Path(args.out).read_text())
        if sample['status'] == 'ok':
            q = load(args.report)
            if q.get('ptx_sha256') != load(OUT / 'manifest.json')['ptx_sha256']:
                sample['reasons'].append('PTX hash mismatch')
            sample['info']['speculation_mode'] = q.get('speculation_mode')
            if sample['info']['speculation_mode'] != ('off' if args.mode == 'mtp0' else args.mode):
                sample['reasons'].append('speculation mode mismatch')
            sample['valid'] = not sample['reasons']
    except Exception as e:
        sample = stats.base_sample(args, side, args.cell, int(n))
        sample['reasons'] = [f'extractor failed: {e}']
    sample['side'] = side
    sample['role'] = mapping[side]['role']
    check = load(OUT / f'{tag}.check.json')
    if not check.get('valid'):
        sample['reasons'].append('qualification report check failed')
        sample['valid'] = False
    sample['source'] = {'report': args.report, 'receipt': str(OUT / f'{tag}.run.json'), 'rc': receipt['rc']}
    stats.append_jsonl(str(OUT / 'samples.jsonl'), [sample])
elif action == 'final':
    def optional(name):
        p = OUT / name
        return load(p) if p.exists() else None
    gate, score, cleanup = optional('gate.json'), optional('score-compare.json'), optional('cleanup.json')
    result = {'schema': 'k17408-result-v1', 'comparison': 'same binary OFF vs ON, NOT NInfer comparison',
              'side_mapping': mapping, 'score': score, 'design': optional('design.json'), 'gate': gate,
              'report_exit_code': optional('report-exit.json'), 'gate_exit_code': optional('gate-exit.json'),
              'cleanup': cleanup, 'manifest': optional('manifest.json')}
    result['overall'] = gate['verdict'] if gate and cleanup and cleanup['restored'] and cleanup['owned_processes_stopped'] and score and score['bit_identical'] else 'FAIL'
    write('result.json', result)
    print(json.dumps({'overall': result['overall'], 'gate': gate and gate['verdict'], 'bit_identical': score and score['bit_identical']}), flush=True)
