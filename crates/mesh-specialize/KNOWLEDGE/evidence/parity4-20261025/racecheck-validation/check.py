#!/usr/bin/env python3
"""Validate bounded racecheck evidence; this does not collect GPU evidence."""
import hashlib
import json
import re
import sys
import subprocess
import tempfile
from pathlib import Path


class Invalid(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise Invalid(message)


def obj(value, keys, where):
    require(type(value) is dict and set(value) == set(keys), where + ': fields')
    return value


def text(value, where):
    require(type(value) is str and bool(value.strip()), where + ': string')
    return value


def number(value, where, minimum=0):
    require(type(value) is int and value >= minimum, where + ': integer')
    return value


def unique_strings(value, where):
    require(type(value) is list and bool(value), where + ': nonempty list')
    for item in value:
        text(item, where)
    require(len(set(value)) == len(value), where + ': duplicates')
    return set(value)


def load(path):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, 'duplicate JSON key: ' + key)
            result[key] = value
        return result
    return json.loads(Path(path).read_text(), object_pairs_hook=pairs,
                      parse_constant=lambda x: (_ for _ in ()).throw(Invalid('non-finite JSON')))


def artifact(ref, base):
    obj(ref, ('path', 'sha256'), 'artifact')
    path = Path(text(ref['path'], 'artifact path'))
    digest = text(ref['sha256'], 'artifact sha256')
    require(re.fullmatch('[0-9a-f]{64}', digest) is not None, 'bad artifact sha256')
    path = path if path.is_absolute() else base / path
    hasher = hashlib.sha256()
    size = 0
    with path.open('rb') as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            hasher.update(chunk)
    require(size > 0 and hasher.hexdigest() == digest, 'artifact mismatch: ' + str(path))
    return path


def config(value, base):
    obj(value, ('schema', 'scope', 'case', 'kv', 'graph', 'selectors', 'environment',
                'gpu', 'tools', 'inputs') +
        (('ordinary_verify_policy_expectation',) if type(value) is dict and
         'ordinary_verify_policy_expectation' in value else ()), 'config')
    expectation = value.get('ordinary_verify_policy_expectation')
    require(expectation is None or type(expectation) is str and
            expectation == 'ordinary-exact-default-v1', 'ordinary verify policy expectation')
    require(value['schema'] == 'racecheck-config-v1', 'config schema')
    require(value['scope'] == 'boundary-2049', 'unsupported scope')
    require(value['kv'] in ('bf16', 'fp8') and value['graph'] in ('auto', 'off'), 'kv/graph')
    obj(value['case'], ('prompt_tokens', 'chunk_rows', 'capacity', 'output_tokens', 'path',
                        'depth', 'graph', 'kv', 'stop_tokens', 'failure'), 'case')
    expected = dict(prompt_tokens=2049, chunk_rows=2048, capacity=40960, output_tokens=16,
                    path='fresh', depth=4, graph=value['graph'], kv=value['kv'],
                    stop_tokens=[], failure='none')
    require(value['case'] == expected, 'not the fixed boundary case')
    require(type(value['selectors']) is dict, 'selectors')
    for k, v in value['selectors'].items():
        text(k, 'selector'); text(v, 'selector value')
    obj(value['environment'], ('execution', 'stream_max_rows', 'canonical_target',
                               'decode_graph', 'verify_graph'), 'environment')
    env = value['environment']
    if expectation is not None:
        require(value['selectors'] == {} and env['canonical_target'] == 'off',
                'ordinary default requires empty selectors and canonical off')
    require(env['execution'] == 'stream' and env['stream_max_rows'] == 2048 and
            env['canonical_target'] in ('on', 'off') and env['decode_graph'] == value['graph'] and
            env['verify_graph'] == value['graph'], 'environment mismatch')
    obj(value['gpu'], ('device', 'architecture', 'driver', 'cuda'), 'gpu')
    for v in value['gpu'].values(): text(v, 'gpu identity')
    obj(value['tools'], ('sanitizer', 'profiler', 'disassembler', 'replay'), 'tools')
    for tool in value['tools'].values():
        obj(tool, ('version', 'binary'), 'tool'); text(tool['version'], 'tool version')
        artifact(tool['binary'], base)
    obj(value['inputs'], ('xtask', 'ptx', 'model', 'prompt'), 'inputs')
    for ref in value['inputs'].values(): artifact(ref, base)


def token_ids(value, where):
    require(type(value) is list and all(type(n) is int and 0 <= n <= 0xffffffff for n in value), where)
    return value


def prompt_ids(path):
    parts = path.read_text().strip().split(',')
    require(all(re.fullmatch(r'\+?[0-9]+', part.strip(), flags=re.ASCII) for part in parts), 'invalid prompt IDs')
    return token_ids([int(part.strip()) for part in parts], 'prompt ID out of range')


def ordinary_verify_execution(report):
    execution = report.get('execution')
    require(type(execution) is dict, 'ordinary policy execution missing')
    canonical = execution.get('canonical_target')
    require(type(canonical) is dict and canonical.get('enabled') is False,
            'ordinary policy requires canonical off')
    gdn = execution.get('gdn_fusion_schedule')
    require(type(gdn) is dict and type(gdn.get('canonical_input')) is dict,
            'ordinary policy application missing')
    g = gdn['canonical_input']
    marker = g.get('ordinary_verify_policy')
    obj(marker, ('schema', 'selection', 'source', 'effective'), 'ordinary policy marker')
    require(marker['schema'] == 'ordinary-verify-policy-v1' and
            marker['selection'] == 'ordinary-exact' and marker['source'] == 'binary-default',
            'ordinary policy marker identity')
    effective = obj(marker['effective'], ('input', 'output', 'mlp', 'attention'),
                    'ordinary policy effective')
    require(all(v is True for v in effective.values()), 'ordinary policy effective flags')
    require(g.get('requested') is True and g.get('handles_resolved') is True and
            g.get('full_canonical_precedence') is False, 'ordinary policy resolution')
    for section, resolved, counts in (
        (g, None, ('qkv_enqueues', 'z_enqueues', 'recorded_conv_enqueues')),
        (g.get('output'), 'handle_resolved', ('enqueues',)),
        (g.get('verify_mlp'), 'handles_resolved', ('nvfp4_swiglu_enqueues',
            'nvfp4_down_add_enqueues', 'fp8_gate_enqueues', 'fp8_up_enqueues',
            'fp8_silu_enqueues', 'fp8_down_add_enqueues')),
        (g.get('verify_attention'), 'handles_resolved', ('q_with_gate_enqueues',
            'k_enqueues', 'v_enqueues', 'output_add_enqueues', 'split_reduce_enqueues')),
    ):
        require(type(section) is dict, 'ordinary application section')
        if resolved:
            require(section.get('requested') is True and section.get(resolved) is True,
                    'ordinary application handle')
        for name in counts:
            number(section.get(name), 'ordinary application counter ' + name, 1)


def receipt(path, expected_hash, case, prompt, replay_ref, base, expectation=None):
    report = load(path)
    require(type(report) is dict and report.get('all_passed') is True and
            report.get('schema') == 'prefill-boundary-v2' and
            report.get('claim') == 'phase-b-evidence-only' and
            'error' in report and report['error'] is None, 'invalid native receipt')
    if expectation is not None:
        require(expectation == 'ordinary-exact-default-v1', 'unsupported receipt policy')
        ordinary_verify_execution(report)
    request = report.get('request')
    require(type(request) is dict and token_ids(request.get('tokens'), 'invalid request IDs') ==
            prompt[:case['prompt_tokens']] and len(prompt) >= case['prompt_tokens'], 'receipt prompt')
    require({k: v for k, v in request.items() if k != 'tokens'} ==
            {k: v for k, v in case.items() if k != 'prompt_tokens'}, 'receipt case')
    ids = []
    for arm in ('run', 'skip'):
        trial = report.get(arm)
        require(type(trial) is dict and 'failure' in trial and trial['failure'] is None, 'arm failure')
        continuation = trial.get('continuation')
        require(type(continuation) is dict, 'continuation missing')
        ordinary = token_ids(continuation.get('ordinary_ids'), 'invalid ordinary IDs')
        speculative = token_ids(continuation.get('speculative_ids'), 'invalid speculative IDs')
        require(len(ordinary) == case['output_tokens'] and ordinary == speculative and
                continuation.get('stopped') is False and
                type(continuation.get('discarded_after_stop')) is int and
                continuation['discarded_after_stop'] == 0, 'continuation mismatch')
        ids.append(ordinary)
    require(ids[0] == ids[1], 'run/skip continuation mismatch')
    executable = artifact(replay_ref, base).resolve()
    with tempfile.TemporaryDirectory(prefix='racecheck-replay-') as directory:
        output = Path(directory) / 'verdict.json'
        result = subprocess.run([str(executable), 'specialize', 'qwen-prefill-boundary-check',
                                 'replay', '--report', str(path.resolve()), '--output', str(output)],
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=1800,
                                text=True)
        require(result.returncode == 0, 'native replay failed: ' + result.stderr[-2048:])
        verdict = load(output)
        require(type(verdict) is dict and verdict.get('all_passed') is True and verdict == {
            'schema': 'prefill-boundary-replay-v1', 'input_report_sha256': expected_hash,
            'all_passed': True, 'error': None, 'claim': 'phase-b-evidence-only',
            'comparator': 'mesh_specialize::kernels::prefill_boundary_check::compare::trials',
        }, 'invalid native replay verdict')
    # Reject changes across the two reads and execution; immutable inputs are required.
    artifact(replay_ref, base)
    require(hashlib.sha256(path.read_bytes()).hexdigest() == expected_hash, 'receipt changed during replay')


def logs(path):
    data = path.read_text()
    require(re.search(r'RACECHECK SUMMARY: 0 hazards displayed \(0 errors, 0 warnings\)', data), 'missing clean summary')
    require(not re.search(r'ERROR SUMMARY:\s*[1-9][0-9,]* errors|RACECHECK SUMMARY:\s*[1-9][0-9,]* hazards|[1-9][0-9,]* errors,|[1-9][0-9,]* warnings\)', data), 'contradictory summary')


def validate(current_path, manifest_path, families_path):
    current_path = Path(current_path).resolve()
    manifest_path = Path(manifest_path).resolve()
    families_path = Path(families_path).resolve()
    current, manifest, families = map(load, (current_path, manifest_path, families_path))
    config(current, current_path.parent)
    prompt = prompt_ids(artifact(current['inputs']['prompt'], current_path.parent))
    all_launched = type(manifest) is dict and manifest.get('schema') == 'racecheck-coverage-v2'
    obj(manifest, ('schema', 'config', 'trace', 'sass', 'trace_inventory', 'sass_inventory', 'symbols') +
        (('obligation_rule',) if all_launched else ()), 'manifest')
    obj(families, ('schema', 'config', 'families'), 'families')
    require(manifest['schema'] in ('racecheck-coverage-v1', 'racecheck-coverage-v2') and
            families['schema'] == 'racecheck-families-v1', 'schema')
    if all_launched:
        require(manifest['obligation_rule'] == 'all-launched-full-v1', 'obligation rule')
    # Config paths are resolved relative to CURRENT_CONFIG_JSON in all three documents.
    require(manifest['config'] == current and families['config'] == current, 'configuration mismatch')
    artifact(manifest['trace'], manifest_path.parent)
    artifact(manifest['sass'], manifest_path.parent)
    trace_inventory = load(artifact(manifest['trace_inventory'], manifest_path.parent))
    sass_inventory = load(artifact(manifest['sass_inventory'], manifest_path.parent))
    symbols = manifest['symbols']
    require(type(symbols) is list and bool(symbols), 'empty symbol inventory')
    inventory = {}
    all_ordinals = set()
    for item in symbols:
        obj(item, ('name', 'shared', 'launches', 'mode', 'witnesses'), 'symbol')
        name = text(item['name'], 'symbol'); require(name not in inventory, 'duplicate symbol')
        require(type(item['shared']) is bool or all_launched and item['shared'] is None, 'shared classification')
        if all_launched:
            require(item['mode'] == 'full' and item['witnesses'] == [], 'all-launched requires full mode and no witnesses')
        require(item['mode'] in ('full', 'capped') and (item['shared'] or item['mode'] == 'full'), 'mode')
        require(type(item['launches']) is list and bool(item['launches']), 'launches')
        launches = {}
        classes = set()
        for launch in item['launches']:
            obj(launch, ('ordinal', 'shape', 'classes'), 'launch')
            ordinal = number(launch['ordinal'], 'ordinal', 1)
            require(ordinal not in all_ordinals, 'duplicate global ordinal')
            all_ordinals.add(ordinal)
            text(launch['shape'], 'shape')
            classes |= unique_strings(launch['classes'], 'classes')
            launches[ordinal] = launch
        require(type(item['witnesses']) is list, 'witnesses')
        witnesses = set()
        for ordinal in item['witnesses']:
            number(ordinal, 'witness', 1); require(ordinal not in witnesses and ordinal in launches, 'invalid witness')
            witnesses.add(ordinal)
        if item['mode'] == 'capped':
            require(item['shared'] and bool(witnesses), 'empty capped witnesses')
            covered = set().union(*(set(launches[n]['classes']) for n in witnesses))
            require(covered == classes, 'capped classes missing')
            require({launches[n]['shape'] for n in witnesses} ==
                    {launch['shape'] for launch in launches.values()}, 'capped shapes missing')
        else:
            require(not witnesses, 'unexpected witnesses')
        inventory[name] = (item, launches, witnesses)
    require(trace_inventory == {name: item['launches'] for name, (item, _, _) in inventory.items()}, 'trace inventory mismatch')
    require(sass_inventory == {name: item['shared'] for name, (item, _, _) in inventory.items()}, 'SASS inventory mismatch')
    if all_launched:
        require(type(sass_inventory) is dict and all(type(v) is bool or v is None for v in sass_inventory.values()),
                'SASS classification types')
    else:
        require(any(v[0]['shared'] for v in inventory.values()), 'no shared symbols')
    observed = {name: set() for name in inventory}
    require(type(families['families']) is list and bool(families['families']), 'empty families')
    tags = set()
    for family in families['families']:
        obj(family, ('tag', 'filter', 'skip', 'count', 'race_exit', 'coverage_exit',
                     'race_command', 'coverage_command', 'log', 'receipt', 'raw_dump', 'dump', 'observed'), 'family')
        tag = text(family['tag'], 'tag'); require(tag not in tags, 'duplicate family'); tags.add(tag)
        filt = text(family['filter'], 'filter')
        skip = number(family['skip'], 'skip')
        count = family['count']
        require(count is None or type(count) is int and count > 0, 'count')
        require(type(family['race_exit']) is int and family['race_exit'] == 0 and
                type(family['coverage_exit']) is int and family['coverage_exit'] == 0, 'tool exit')
        artifact(family['race_command'], families_path.parent)
        artifact(family['coverage_command'], families_path.parent)
        artifact(family['raw_dump'], families_path.parent)
        logs(artifact(family['log'], families_path.parent))
        receipt(artifact(family['receipt'], families_path.parent), family['receipt']['sha256'],
                current['case'], prompt, current['tools']['replay']['binary'], current_path.parent,
                current.get('ordinary_verify_policy_expectation'))
        dump = load(artifact(family['dump'], families_path.parent))
        require(dump == {'filter': filt, 'skip': skip, 'count': count, 'observed': family['observed']}, 'dump mismatch')
        require(type(family['observed']) is dict and bool(family['observed']), 'empty observation')
        expected_window = {name: {n for n in launches if n > skip and (count is None or n <= skip + count)}
                           for name, (_, launches, _) in inventory.items() if filt in name}
        expected_window = {name: values for name, values in expected_window.items() if values}
        require(set(family['observed']) == set(expected_window), 'window symbols mismatch')
        for name, ordinals in family['observed'].items():
            require(name in inventory and filt in name, 'unknown or unmatched symbol')
            require(type(ordinals) is list and bool(ordinals), 'empty ordinals')
            require(all(type(n) is int for n in ordinals) and set(ordinals) == expected_window[name], 'window count mismatch')
            for ordinal in ordinals:
                number(ordinal, 'observed ordinal', 1)
                require(ordinal in inventory[name][1] and ordinal not in observed[name], 'bad or duplicate observation')
                require(ordinal > skip and (count is None or ordinal <= skip + count), 'ordinal outside window')
                observed[name].add(ordinal)
    for name, (item, launches, witnesses) in inventory.items():
        if all_launched or item['shared']:
            required = set(launches) if item['mode'] == 'full' else witnesses
            require(required <= observed[name], 'coverage incomplete: ' + name)
    result = {'schema': 'racecheck-validation-v1', 'passed': True, 'scope': current['scope'],
            'coverage': 'bounded-capped' if any(v[0]['mode'] == 'capped' for v in inventory.values()) else 'full-launches',
            'excluded_scope': 'small-row-6-11'}
    if all_launched:
        result.update(obligation_rule='all-launched-full-v1', obligation_coverage='full-launches',
                      address_space_classification='unresolved' if any(v[0]['shared'] is None for v in inventory.values()) else 'reviewed',
                      isa_proof=False)
    return result


def main(argv):
    if len(argv) != 5:
        print('usage: check.py CURRENT_CONFIG_JSON COVERAGE_MANIFEST_JSON FAMILY_RECEIPTS_JSON OUTPUT_JSON', file=sys.stderr)
        return 2
    try:
        result = validate(*argv[1:4])
        rc = 0
    except (Invalid, OSError, ValueError, TypeError, KeyError, AttributeError, subprocess.TimeoutExpired) as exc:
        result = {'schema': 'racecheck-validation-v1', 'passed': False, 'error': str(exc)}
        rc = 1
    try:
        with Path(argv[4]).open('x') as output:
            output.write(json.dumps(result, sort_keys=True, indent=2) + '\n')
    except OSError as exc:
        print('output refused: ' + str(exc), file=sys.stderr)
        if rc:
            print('validation: ' + result['error'], file=sys.stderr)
        return 2
    return rc


if __name__ == '__main__':
    sys.exit(main(sys.argv))
