#!/usr/bin/env python3
"""Inventory retained new-default family observations; never collect or approve coverage."""
import importlib.util
import json
from pathlib import Path
import re
import shlex
import sys

spec = importlib.util.spec_from_file_location('fresh_family_reuse', Path(__file__).with_name('reuse.py'))
reuse = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reuse)
c = reuse.c


def absolute(value):
    p = Path(value)
    c.require(p.is_absolute() and str(p) == str(value) and p.resolve() == p, 'canonical absolute path required')
    return p


def inventory(collection, digest_manifest):
    root, digest_manifest = absolute(collection), absolute(digest_manifest)
    refs = {}

    def ref(p):
        p = absolute(p)
        c.require(p.is_file() and not p.is_symlink(), 'missing regular input: ' + str(p))
        value = dict(path=str(p), sha256=reuse.file_hash(p))
        c.require(str(p) not in refs or refs[str(p)] == value, 'input changed during inventory')
        refs[str(p)] = value
        return value

    def text(p):
        ref(p)
        return p.read_text()

    def load(p):
        ref(p)
        return c.load(p)

    def sums(p, local=False):
        result = []
        for line in text(p).splitlines():
            m = re.fullmatch(r'([0-9a-f]{64})  (.+)', line)
            c.require(m is not None, 'invalid checksum line')
            name = Path(m[2])
            if local:
                c.require(not name.is_absolute() and '..' not in name.parts, 'escaping collection checksum')
                name = root / name
            else:
                c.require(name.is_absolute(), 'input checksum must be absolute')
            name = absolute(name)
            c.require(name not in [p for p, _ in result], 'duplicate checksum input')
            c.require(ref(name)['sha256'] == m[1], 'checksum mismatch: ' + str(name))
            result.append((name, m[1]))
        c.require(bool(result), 'empty checksum manifest')
        return result

    inputs = sums(digest_manifest)
    c.require(len(inputs) == 14, 'expected family collector ordered 14-input manifest')
    for name in ('expected-inputs.sha256', 'inputs-before.sha256', 'inputs-after.sha256'):
        c.require(text(root / name) == text(digest_manifest), 'collection input manifest differs')
    roles = dict(zip(('script', 'collector', 'xtask', 'ptx', 'model', 'prompt', 'families',
                      'runner', 'checker', 'reuse', 'sanitizer', 'replay',
                      'policy', 'supervisor'), [p for p, _ in inputs]))
    c.require(load(roles['policy']) == dict(schema='ordinary-verify-policy-expectation-v1',
              expectation='ordinary-exact-default-v1'), 'input policy expectation mismatch')
    c.require(roles['checker'] == Path(c.__file__).resolve() and roles['reuse'] == Path(reuse.__file__).resolve(), 'validator input identity')
    recorded = sums(root / 'SHA256SUMS', True)
    members = {p for p in root.rglob('*') if p.is_file() or p.is_symlink()}
    c.require({p for p, _ in recorded} == members - {root / 'SHA256SUMS'}, 'collection checksum membership')
    c.require(text(root / 'collector-status.txt') == 'original_exit=0\npostcheck_failed=0\nfinal_exit=0\n', 'collector original/postcheck failure')
    c.require(not (root / 'interrupted-command.exit').exists(), 'interrupted collection')
    for item in ('services', 'containers', 'comfy'):
        c.require(text(root / (item + '-before.txt')) == text(root / (item + '-after.txt')), 'snapshot changed')
    for name in ('input-check-before.log', 'input-check-after.log', 'effective-environment.txt', 'gpu-identity.command',
                 'gpu-identity.log', 'gpu-free.command', 'gpu-free.log', 'sanitizer-version.command', 'sanitizer-version.log',
                 'snapshot-before.log', 'snapshot-after.log', 'cleanup.txt', 'replay-build-version.txt'):
        ref(root / name)
    for name in ('gpu-identity', 'gpu-free', 'sanitizer-version'):
        c.require(text(root / (name + '.exit')).strip() == '0', 'identity/tool command failure')
    c.require(text(root / 'reviewed-families.txt') == text(roles['families']), 'reviewed family list changed')
    plans = []
    for line in text(root / 'family-plan.tsv').splitlines():
        fields = line.split('\t')
        c.require(len(fields) == 4 and re.fullmatch(r'[A-Za-z0-9_.-]+', fields[1]), 'invalid family plan')
        tag, filt, skip, count = fields
        c.require(re.fullmatch(r'0|[1-9][0-9]*', skip) and (count == '-' or re.fullmatch(r'[1-9][0-9]*', count)), 'invalid launch window')
        skip, count = int(skip), None if count == '-' else int(count)
        expected = filt if count is None else filt + (f'-s{skip}' if skip else '') + f'-c{count}'
        c.require(tag == expected and (count is not None or skip == 0) and tag not in [p['tag'] for p in plans], 'invalid/duplicate family tag')
        plans.append(dict(tag=tag, filter=filt, skip=skip, count=count))
    c.require(plans and text(root / 'completed-families.txt').splitlines() == [p['tag'] for p in plans], 'incomplete family collection')
    reviewed = text(roles['families']).splitlines()
    c.require(len(reviewed) == len(plans), 'reviewed plan length')
    for row, plan in zip(reviewed, plans):
        parts = row.split(':')
        c.require(1 <= len(parts) <= 3 and parts[0] == plan['filter'], 'reviewed filter mismatch')
        c.require(all(re.fullmatch(r'0|[1-9][0-9]*', p) for p in parts[1:]), 'reviewed window syntax')
        c.require((int(parts[1]) if len(parts) == 3 else 0) == plan['skip'] and
                  (int(parts[-1]) if len(parts) > 1 else None) == plan['count'], 'reviewed window mismatch')
    cases = load(root / 'cases.json')
    c.require(type(cases) is list and len(cases) == 1 and type(cases[0]) is dict, 'single case required')
    case = cases[0]
    c.require(case.get('kv') in ('bf16', 'fp8') and case.get('graph') in ('off', 'auto') and case == dict(
        prompt_tokens=2049, chunk_rows=2048, capacity=40960, output_tokens=16, path='fresh', depth=4,
        graph=case['graph'], kv=case['kv'], stop_tokens=[], failure='none'), 'unsupported collection case')
    config = dict(selectors={}, kv=case['kv'], graph=case['graph'], case=case, environment=dict(canonical_target='off'))
    env = dict(CUDA_VISIBLE_DEVICES='0', MESH_SPECIALIZE_EXECUTION='stream', MESH_SPECIALIZE_STREAM_MAX_ROWS='2048',
        MESH_SPECIALIZE_KV_DTYPE=case['kv'], MESH_SPECIALIZE_DECODE_GRAPH=case['graph'],
        MESH_SPECIALIZE_VERIFY_GRAPH=case['graph'], MESH_SPECIALIZE_CANONICAL_TARGET='off')
    effective = {}
    for line in text(root / 'effective-environment.txt').splitlines():
        key, sep, value = line.partition('=')
        c.require(sep and key not in effective, 'effective environment syntax/duplicate'); effective[key] = value
    c.require({k: v for k, v in effective.items() if k.startswith('MESH_SPECIALIZE_') or k == 'CUDA_VISIBLE_DEVICES'} == env, 'effective selector mismatch')
    prompt = c.prompt_ids(roles['prompt'])
    observations = []
    for family in plans:
        tag = family['tag']
        family['raw_dump'] = ref(root / (tag + '.dump'))
        family['receipt'] = ref(root / ('out-' + tag) / 'case-0000.json')
        c.require(load(root / (tag + '.environment.json')) == env, 'explicit or wrong family selectors')
        sums(root / (tag + '.environment.sha256'))
        c.require(text(root / (tag + '.environment.sha256')) == reuse.file_hash(root / (tag + '.environment.json')) + '  ' + str(root / (tag + '.environment.json')) + '\n', 'environment checksum binding')
        for tool, stem in (('racecheck', tag), ('memcheck', tag + '.coverage')):
            for suffix in ('', '-replay'):
                c.require(text(root / (stem + suffix + '.exit')).strip() == '0', 'family/replay original exit')
                ref(root / (stem + suffix + '.log'))
            command = root / (stem + '.command'); ref(command)
            reuse.command(command, tool, family, config, roles['sanitizer'], roles['xtask'], roles['model'], roles['prompt'], roles['ptx'], root)
            c.require(shlex.split(text(command))[-1] == str(root / (('out-' if tool == 'racecheck' else 'cov-') + tag)), 'native output directory')
            reportpath = root / (('out-' if tool == 'racecheck' else 'cov-') + tag) / 'case-0000.json'
            report = load(reportpath)
            c.require(report.get('schema') == 'prefill-boundary-v2' and report.get('claim') == 'phase-b-evidence-only' and report.get('all_passed') is True and 'error' in report and report['error'] is None, 'native receipt')
            c.ordinary_verify_execution(report)
            c.require(report.get('request') == dict({k: v for k, v in case.items() if k != 'prompt_tokens'}, tokens=prompt[:2049]) and len(prompt) >= 2049, 'native request')
            continuations = []
            for arm in ('run', 'skip'):
                trial = report.get(arm); c.require(type(trial) is dict and 'failure' in trial and trial['failure'] is None, 'native arm failure')
                cont = trial.get('continuation'); c.require(type(cont) is dict, 'missing continuation')
                ids = c.token_ids(cont.get('ordinary_ids'), 'ordinary IDs')
                c.require(len(ids) == 16 and ids == c.token_ids(cont.get('speculative_ids'), 'speculative IDs') and cont.get('stopped') is False and type(cont.get('discarded_after_stop')) is int and cont['discarded_after_stop'] == 0, 'native continuation')
                continuations.append(ids)
            c.require(continuations[0] == continuations[1], 'run/skip drift')
            verdict = load(root / (stem + '-replay.json'))
            c.require(verdict == dict(schema='prefill-boundary-replay-v1', input_report_sha256=ref(reportpath)['sha256'], all_passed=True, error=None, claim='phase-b-evidence-only', comparator='mesh_specialize::kernels::prefill_boundary_check::compare::trials'), 'retained replay verdict')
            argv = shlex.split(text(root / (stem + '-replay.command')))
            c.require(argv == ['env', *[k + '=' + v for k, v in env.items()], str(roles['replay']), 'specialize', 'qwen-prefill-boundary-check', 'replay', '--report', str(reportpath), '--output', str(root / (stem + '-replay.json'))], 'retained replay command')
        reuse.strict_log(root / (tag + '.log'))
        dump = text(root / (tag + '.dump'))
        c.require(len(re.findall(r'(?m)^=========\s+ERROR SUMMARY:\s*0 errors\s*$', dump)) == 1 and not re.search(r'(?im)^=========\s+(?:Invalid|Uninitialized|Misaligned|Fatal|Warning|Error(?! SUMMARY)|RACECHECK SUMMARY)\b', dump), 'unclean coverage dump')
        observed = reuse.raw_observed(root / (tag + '.dump')); ordinals = [n for ids in observed.values() for n in ids]
        c.require(len(ordinals) == len(set(ordinals)) and all(family['filter'] in name for name in observed), 'duplicate ordinal or unmatched symbol')
        c.require(all(n > family['skip'] and (family['count'] is None or n <= family['skip'] + family['count']) for n in ordinals), 'ordinal outside original window')
        counts = {}
        for line in text(root / (tag + '.coverage')).splitlines():
            parts = line.split(' ')
            c.require(len(parts) == 2 and parts[0] not in counts and re.fullmatch('[1-9][0-9]*', parts[1]), 'coverage count syntax')
            counts[parts[0]] = int(parts[1])
        c.require(counts == {name: len(ids) for name, ids in observed.items()}, 'raw/count mismatch')
        observations.append(dict(tag=tag, filter=family['filter'], skip=family['skip'], count=family['count'], observed={k: sorted(v) for k, v in sorted(observed.items())}))
    ref(Path(__file__).resolve())
    for value in list(refs.values()): c.require(ref(Path(value['path'])) == value, 'input changed during audit')
    c.require({p for p in root.rglob('*') if p.is_file() or p.is_symlink()} == members, 'collection membership changed')
    return dict(schema='fresh-family-inventory-v1', independently_reviewed=False, native_qualification=False,
        collector_input_roles={name: ref(path) for name, path in roles.items()},
        ordinary_verify_policy_expectation='ordinary-exact-default-v1', case=case, observations=observations,
        read_inputs=sorted(refs.values(), key=lambda r: r['path']), limitations=[
            'retained replay outputs checked; replay not executed by this producer',
            'no trace/SASS alignment, shape/class derivation, witness choice or shared-symbol union approval',
            'candidate inventory only; independent review and runner postcollection admission still required'])


def main(argv):
    if len(argv) != 4: return 2
    try:
        output = absolute(argv[3])
        c.require(not output.exists() and not output.is_symlink() and not output.is_relative_to(absolute(argv[1])), 'output must be new and outside collection')
        value = inventory(argv[1], argv[2])
        with output.open('x') as f: json.dump(value, f, indent=2); f.write('\n')
        return 0
    except (c.Invalid, OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        print('fresh family inventory rejected: ' + str(exc), file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main(sys.argv))
