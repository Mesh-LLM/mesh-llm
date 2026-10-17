# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# How to run: python3 -B replay.py FRESH_QA_ROOT
"""One bounded replay of the supplied A/B archives, without importing collectors."""
import collections
import copy
import hashlib
import json
import math
import pathlib
import subprocess
import sys
import shutil

ROOT = pathlib.Path(sys.argv[1])
A = pathlib.Path('/home/ndizazzo/dev/mesh/worktrees/commit-wall-20261017.q1iXz3/qa-a')
B = pathlib.Path('/home/ndizazzo/dev/mesh/worktrees/item26-matrix-20261017.EoD2WZ/item26-b/raw')
COLLECT = ROOT / 'collector' / 'collect.py'
for directory in ('expect', 'cli', 'mutations'):
    (ROOT / directory).mkdir()
RESULTS = []
CHECKS = []
BINDINGS = []


def digest(path: pathlib.Path) -> str:
    hasher = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


def save(path: pathlib.Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def invoke(label: str, argv: list[str]) -> subprocess.CompletedProcess:
    result = subprocess.run(argv, capture_output=True, timeout=60, check=False)
    stem = ROOT / 'cli' / label
    stem.with_suffix('.stdout').write_bytes(result.stdout)
    stem.with_suffix('.stderr').write_bytes(result.stderr)
    inputs = {argv[index + 1]: digest(pathlib.Path(argv[index + 1]))
              for index, arg in enumerate(argv) if arg in
              ('--report', '--expect', '--trial', '--map', '--request-log')}
    record = dict(label=label, argv=argv, rc=result.returncode,
                  stdout=result.stdout.decode(), stderr=result.stderr.decode(), input_sha256=inputs)
    RESULTS.append(record)
    save(stem.with_suffix('.json'), record)
    return result


def verify_output(result: subprocess.CompletedProcess, expected, actual: int) -> None:
    assert result.returncode == 0, (RESULTS[-1]['label'], result.stderr)
    output = json.loads(result.stdout)
    assert result.stderr == b''
    assert output['actual_output_tokens'] == actual
    for key in ('mode', 'kv', 'capacity', 'prompt_tokens', 'requested_output_tokens'):
        assert output[key] == expected[key], key
    assert output['cross_engine_qualified'] is False
    assert output['throughput_eligible'] is (actual > 1)
    match actual:
        case 1:
            assert output['wall_seconds'] == 0
            assert output['recomputed_tokens_per_second'] is None
        case _:
            assert math.isclose(output['recomputed_tokens_per_second'],
                                (actual - 1) / output['wall_seconds'], rel_tol=1e-12)
    for source in output['sources']:
        assert source['sha256'] == digest(pathlib.Path(source['path']))
    CHECKS.append(dict(label=RESULTS[-1]['label'], normalized_counts_rate_sources=True))


original_paths = sorted({p for base in (A, B) for p in base.rglob('*') if p.is_file()})
history = pathlib.Path('/tmp/accepted-output-qa-20261017.HurMRI')
history_before = {str(path): digest(path) for path in history.rglob('*') if path.is_file()}
save(ROOT / 'historical-before.json', history_before)
save(ROOT / 'tool-hashes.json', {tool: dict(path=str(pathlib.Path(shutil.which(tool)).resolve()),
     sha256=digest(pathlib.Path(shutil.which(tool)).resolve())) for tool in ('python3', 'curl', 'systemctl')})
before = {str(path): digest(path) for path in original_paths}
save(ROOT / 'originals-before.json', before)
collector_before = {str(path.relative_to(ROOT / 'collector')): digest(path)
                    for path in (ROOT / 'collector').rglob('*') if path.is_file()}
save(ROOT / 'collector-before.json', collector_before)
invoke('health-before', ['curl', '--silent', '--show-error', '--include', '--max-time', '5',
                         'http://127.0.0.1:1235/health'])
invoke('units-before', ['systemctl', '--user', 'show', 'ninfer-qwen38.service',
                        'battlecity-comfy.service', '-p', 'Id', '-p', 'ActiveState', '-p', 'SubState', '-p', 'MainPID'])
invoke('python-version', [sys.executable, '--version'])
assert invoke('help', [sys.executable, '-B', str(COLLECT), '--help']).returncode == 0
tests = invoke('unit-tests', [sys.executable, '-B', '-m', 'unittest', 'discover', '-s', str(COLLECT.parent), '-v'])
assert tests.returncode == 0 and b'Ran 31 tests' in tests.stderr
manifest = json.loads((A / 'manifest.json').read_text())
model = pathlib.Path('/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer')
ptx = A.parent / 'bundle/probes.ptx'
artifact_hashes = {str(path): digest(path) for path in (model, ptx)}
assert all(value == manifest['hashes'][path] for path, value in artifact_hashes.items())
save(ROOT / 'verified-artifacts.json', artifact_hashes)
ours_cases = []
for line in (A / 'plan.tsv').read_text().splitlines():
    tag, fixture, graph, mode, requested, kv = line.split('\t')
    tokens = [int(item) for item in (A / 'fixtures' / (fixture + '.txt')).read_text().strip().split(',')]
    expected = dict(mode=mode, kv=kv, capacity=40960, prompt_tokens=len(tokens),
                    requested_output_tokens=int(requested), model_sha256=artifact_hashes[str(model)],
                    ptx_sha256=artifact_hashes[str(ptx)], prompt_token_ids_sha256_le_u32=
                    hashlib.sha256(b''.join(token.to_bytes(4, 'little') for token in tokens)).hexdigest())
    expect_path = ROOT / 'expect' / (tag + '.json')
    save(expect_path, expected)
    BINDINGS.append(dict(tag=tag, plan_line=line, fixture_sha256=digest(A / 'fixtures' / (fixture + '.txt'))))
    for build in ('instrumented', 'control'):
        report = A / 'raw' / (tag + '-' + build + '.json')
        result = invoke('ours-' + tag + '-' + build, [sys.executable, '-B', str(COLLECT),
                        'ours', '--report', str(report), '--expect', str(expect_path)])
        if int(requested) == 1:
            assert result.returncode == 1 and result.stdout == b''
            continue
        raw = json.loads(report.read_text())
        rep = raw['repetitions'][0]
        if build == 'control':
            assert result.returncode == 1 and result.stdout == b''
            assert 'committed_output_timing' not in rep
            assert result.stderr == b'collect: invalid or inconsistent committed_output_timing\n'
            continue
        actual = len(rep['generated_token_ids'])
        verify_output(result, expected, actual)
        timing = rep['committed_output_timing']
        groups = actual if mode == 'off' else rep['speculation']['rounds'] + 1
        assert timing['commit_groups'] == groups
        ours_cases.append(dict(tag=tag, mode=mode, graph_requested=graph, kv=kv, fixture=fixture,
                               actual=actual, rc=result.returncode, decode_graph=raw['execution']['stream_forward']['decode_graph'],
                               max_rows=raw['execution']['stream_forward']['max_rows']))
ninfer_cases = []
for log in sorted(B.glob('ninfer-*-requests.jsonl')):
    tag = log.name.removesuffix('-requests.jsonl')
    mapping = B / (tag + '-map.json')
    entry, = json.loads(mapping.read_text())
    trials = [path for path in (B / tag).glob('trial-*.json') if path.name != 'trial-warmup.json']
    trial, = trials
    records = [json.loads(line) for line in log.read_text().splitlines()]
    start, = [event for event in records if event['event'] == 'server_start']
    measured, = [event for event in records if event['event'] == 'request_start' and
                 event['request']['requested_output_tokens'] == entry['request_body']['max_tokens']]
    warmup, = [event for event in records if event['event'] == 'request_start' and
               event['request']['requested_output_tokens'] == entry['warmup_output_tokens']]
    engine = start['engine']
    mode = {0: 'off', 1: 'mtp1', 4: 'mtp4'}[engine['speculative_draft_window']]
    kv = {'bf16': 'bf16', 'fp8-e4m3-row256': 'fp8'}[engine['kv_cache']]
    expected = dict(mode=mode, kv=kv, capacity=engine['kv_capacity'], prompt_tokens=entry['input_tokens'],
                    requested_output_tokens=entry['request_body']['max_tokens'], trial_id=entry['id'],
                    request_id=measured['request']['request_id'], server_instance_id=start['server_instance_id'])
    assert measured['server_instance_id'] == start['server_instance_id']
    expect_path = ROOT / 'expect' / (tag + '.json')
    save(expect_path, expected)
    BINDINGS.append(dict(tag=tag, startup=start, measured_start=measured, warmup_start=warmup,
                         association='supplied/corroborated, not independently proven trial/server join or token-ID identity'))
    argv = [sys.executable, '-B', str(COLLECT), 'ninfer', '--trial', str(trial), '--map', str(mapping),
            '--request-log', str(log), '--expect', str(expect_path)]
    result = invoke(tag, argv)
    raw = json.loads(trial.read_text())
    timing = raw['observation']['timings']
    actual = raw['observation']['usage']['completion_tokens']
    assert timing['predicted_n'] == actual
    assert math.isclose(timing['predicted_per_second'], (actual - 1) / (timing['predicted_ms'] / 1000), rel_tol=1e-9)
    verify_output(result, expected, actual)
    ninfer_cases.append(dict(tag=tag, mode=mode, kv=kv, startup_kv=engine['kv_cache'],
                             actual=actual, rc=result.returncode, proposal_head=engine['proposal_head'],
                             cuda_graph=engine['cuda_graph'], prefill_chunk=engine['prefill_chunk']))
    if tag == 'ninfer-mtp1-bf16-story-128-rep3':
        negative_argv = argv
        negative_warmup = warmup['request']['request_id']
assert len(ours_cases) == 52 and len(ninfer_cases) == 245
assert all(case['rc'] == 0 for case in ours_cases + ninfer_cases)
assert len(CHECKS) == 297
save(ROOT / 'bindings.json', BINDINGS)
save(ROOT / 'coverage.json', dict(ours=ours_cases, ninfer=ninfer_cases, excluded_warmup_trials=245))
for mutation in ('missing-clock', 'altered-rate', 'bool-count'):
    tag = 'story-128-auto-mtp1-2-bf16'
    raw = json.loads((A / 'raw' / (tag + '-instrumented.json')).read_text())
    timing = raw['repetitions'][0]['committed_output_timing']
    match mutation:
        case 'missing-clock':
            del timing['wall_seconds']
        case 'altered-rate':
            timing['tokens_per_second'] *= 1.2
        case 'bool-count':
            timing['output_tokens'] = True
    path = ROOT / 'mutations' / (mutation + '.json')
    save(path, raw)
    result = invoke(mutation, [sys.executable, '-B', str(COLLECT), 'ours', '--report', str(path),
                              '--expect', str(ROOT / 'expect' / (tag + '.json'))])
    assert result.returncode == 1 and result.stdout == b''
for mutation in ('changed-request-body', 'warmup-request', 'terminal-late-content',
                 'terminal-late-reasoning', 'terminal-late-tool', 'contradictory-finish-before',
                 'contradictory-finish-after'):
    argv = copy.copy(negative_argv)
    flag = '--expect' if mutation == 'warmup-request' else '--trial'
    index = argv.index(flag) + 1
    raw = json.loads(pathlib.Path(argv[index]).read_text())
    match mutation:
        case 'changed-request-body':
            raw['request_body']['messages'][0]['content'] += ' changed'
        case 'warmup-request':
            raw['request_id'] = negative_warmup
        case 'terminal-late-content' | 'terminal-late-reasoning' | 'terminal-late-tool':
            delta = {'terminal-late-content': {'content': 'late'},
                     'terminal-late-reasoning': {'reasoning_content': 'late'},
                     'terminal-late-tool': {'tool_calls': [{'index': 0}]}}[mutation]
            raw['observation']['records'].append({'data': {'choices': [{'delta': delta, 'finish_reason': None}]}})
        case 'contradictory-finish-before' | 'contradictory-finish-after':
            reason = 'stop' if raw['observation']['finish_reason'] == 'length' else 'length'
            record = {'data': {'choices': [{'delta': {}, 'finish_reason': reason}]}}
            index_record = 0 if mutation.endswith('before') else len(raw['observation']['records'])
            raw['observation']['records'].insert(index_record, record)
    path = ROOT / 'mutations' / (mutation + '.json')
    save(path, raw)
    argv[index] = str(path)
    result = invoke(mutation, argv)
    assert result.returncode == 1 and result.stdout == b''
    if mutation.startswith('terminal-late'):
        assert result.stderr == b'collect: invalid or inconsistent output after terminal SSE timing\n'
    if mutation.startswith('contradictory-finish'):
        assert result.stderr == b'collect: invalid or inconsistent SSE finish reason\n'
after = {str(path): digest(path) for path in original_paths}
save(ROOT / 'originals-after.json', after)
assert before == after
assert len(before) == 3391
history_after = {str(path): digest(path) for path in history.rglob('*') if path.is_file()}
save(ROOT / 'historical-after.json', history_after)
assert history_before == history_after
assert collector_before == {str(path.relative_to(ROOT / 'collector')): digest(path)
                            for path in (ROOT / 'collector').rglob('*') if path.is_file()}
invoke('health-after', ['curl', '--silent', '--show-error', '--include', '--max-time', '5', 'http://127.0.0.1:1235/health'])
invoke('units-after', ['systemctl', '--user', 'show', 'ninfer-qwen38.service', 'battlecity-comfy.service',
                       '-p', 'Id', '-p', 'ActiveState', '-p', 'SubState', '-p', 'MainPID'])
by_label = {result['label']: result for result in RESULTS}
assert all(by_label[name]['rc'] == 0 and '200 OK' in by_label[name]['stdout']
           for name in ('health-before', 'health-after'))
assert by_label['units-before']['stdout'] == by_label['units-after']['stdout']
save(ROOT / 'results.json', RESULTS)
save(ROOT / 'independent-checks.json', CHECKS)
save(ROOT / 'summary.json', dict(ours_rc=dict(collections.Counter(case['rc'] for case in ours_cases)),
                                 ninfer_rc=dict(collections.Counter(case['rc'] for case in ninfer_cases)),
                                 originals_unchanged=len(before), normalized_checks=len(CHECKS),
                                 collector_unchanged=True, owned_running_processes=0))
print((ROOT / 'summary.json').read_text())
