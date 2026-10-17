# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# How to run: python3 -B replay_native.py NEW_ROOT
"""Replay previously admitted archive argv; never run inference."""
import hashlib
import json
import math
import pathlib
import subprocess
import sys
from decimal import Decimal

ROOT = pathlib.Path(sys.argv[1])
PRIOR = pathlib.Path('/tmp/accepted-output-repaired-qa-20261017.AVsOIQ')
A = pathlib.Path('/home/ndizazzo/dev/mesh/worktrees/commit-wall-20261017.q1iXz3/qa-a')
B = pathlib.Path('/home/ndizazzo/dev/mesh/worktrees/item26-matrix-20261017.EoD2WZ/item26-b/raw')
RESULTS = []
CHECKS = []
FAILURES = []


def digest(path: pathlib.Path) -> str:
    with path.open('rb') as stream:
        hasher = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


def save(name: str, value) -> None:
    (ROOT / name).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def snapshot(base: pathlib.Path):
    return {str(path): digest(path) for path in sorted(base.rglob('*')) if path.is_file()}


def invoke(label: str, argv: list[str]):
    result = subprocess.run(argv, capture_output=True, timeout=60, check=False)
    record = dict(label=label, argv=argv, rc=result.returncode,
                  stdout=result.stdout.decode(), stderr=result.stderr.decode())
    RESULTS.append(record)
    save('cli/' + label + '.json', record)
    (ROOT / 'cli' / (label + '.stdout')).write_bytes(result.stdout)
    (ROOT / 'cli' / (label + '.stderr')).write_bytes(result.stderr)
    return record


def observe(phase: str) -> None:
    invoke('health-' + phase, ['curl', '--silent', '--show-error', '--include', '--max-time', '5',
                             'http://127.0.0.1:1235/health'])
    invoke('units-' + phase, ['systemctl', '--user', 'show', 'ninfer-qwen38.service',
                            'battlecity-comfy.service', '-p', 'Id', '-p', 'ActiveState',
                            '-p', 'SubState', '-p', 'MainPID'])


(ROOT / 'cli').mkdir()
before = {str(base): snapshot(base) for base in (A, B, PRIOR, pathlib.Path('/tmp/accepted-output-qa-20261017.HurMRI'))}
code_before = snapshot(ROOT / 'collector')
save('sources-before.json', before)
save('collector-before.json', code_before)
prior_results = json.loads((PRIOR / 'results.json').read_text())
coverage = json.loads((PRIOR / 'coverage.json').read_text())
bindings = {entry['tag']: entry for entry in json.loads((PRIOR / 'bindings.json').read_text())}
selected = [entry for entry in prior_results if entry['label'].startswith('ninfer-') or
            (entry['label'].startswith('ours-') and entry['rc'] == 0)]
assert len(selected) == 297
assert len(coverage['ninfer']) == 245 and len(coverage['ours']) == 52
save('selection.json', selected)
observe('before')
invoke('python-version', [sys.executable, '--version'])
help_result = invoke('help', [sys.executable, '-B', str(ROOT / 'collector/native_request.py'), '--help'])
assert help_result['rc'] == 0
for previous in selected:
    label = previous['label']
    argv = list(previous['argv'])
    assert pathlib.Path(argv[2]).name == 'collect.py'
    argv[2] = str(ROOT / 'collector/native_request.py')
    current_hashes = {path: digest(pathlib.Path(path)) for path in previous['input_sha256']}
    record = invoke(label, argv)
    record['prior_argv'] = previous['argv']
    record['input_sha256'] = current_hashes
    record['input_hashes_match_prior'] = current_hashes == previous['input_sha256']
    try:
        assert record['input_hashes_match_prior'], 'input hashes changed since prior QA'
        expected = json.loads(pathlib.Path(argv[argv.index('--expect') + 1]).read_text())
        match argv[3]:
            case 'ninfer':
                assert label in {item['tag'] for item in coverage['ninfer']}
                trial_path = pathlib.Path(argv[argv.index('--trial') + 1])
                assert trial_path.name != 'trial-warmup.json' and trial_path.is_relative_to(B)
                trial = json.loads(trial_path.read_text())
                mapping, = json.loads(pathlib.Path(argv[argv.index('--map') + 1]).read_text())
                events = [json.loads(line) for line in pathlib.Path(argv[argv.index('--request-log') + 1]).read_text().splitlines()]
                done, = [event for event in events if event['event'] == 'request_done' and
                         event['server_instance_id'] == expected['server_instance_id'] and
                         event['request']['request_id'] == expected['request_id']]
                binding = bindings[label]
                assert binding['measured_start']['request']['request_id'] == expected['request_id']
                assert binding['warmup_start']['request']['request_id'] != expected['request_id']
                assert binding['association'] == 'supplied/corroborated, not independently proven trial/server join or token-ID identity'
                assert mapping['id'] == expected['trial_id']
                assert done['request']['requested_output_tokens'] > mapping['warmup_output_tokens']
                assert done['request']['requested_output_tokens'] == expected['requested_output_tokens']
                actual = trial['observation']['usage']['completion_tokens']
                assert actual == done['result']['completion_tokens']
                total = done['timings_seconds']['total']
                prepare = done['timings_seconds']['prepare']
                difference = total - prepare
                assert math.isfinite(difference) and difference > 0
                assert record['rc'] == 0 and record['stderr'] == '', record['stderr']
                output = json.loads(record['stdout'])
                assert output['native_request_wall_seconds'] == difference
                assert output['schema'] == 'native-request-observation-v1'
                assert output['timing_source_boundary'] == 'ninfer-d44ab584-engine-submitted-through-total-before-final-resets'
                assert output['cross_engine_qualified'] is False
                assert output['engine'] == 'ninfer' and output['binding'] == 'supplied-trial-to-server-request-binding'
                assert output['actual_output_tokens'] == actual
                for key in ('mode', 'kv', 'capacity', 'prompt_tokens', 'requested_output_tokens'):
                    assert output[key] == expected[key], key
                assert {entry['path']: entry['sha256'] for entry in output['sources']} == current_hashes
                assert len(output['sources']) == 4
                assert not any('rate' in key or 'per_second' in key for key in output)
                CHECKS.append(dict(label=label, total=total, prepare=prepare, total_minus_prepare=difference,
                                   total_hex=total.hex(), prepare_hex=prepare.hex(), result_hex=difference.hex(),
                                   decimal_lexeme_difference=str(Decimal(str(total)) - Decimal(str(prepare))),
                                   actual_output_tokens=actual, request_id=expected['request_id'],
                                   server_instance_id=expected['server_instance_id'], verified=True))
            case 'ours':
                report = pathlib.Path(argv[argv.index('--report') + 1])
                repetition, = json.loads(report.read_text())['repetitions']
                assert 'committed_output_timing' in repetition
                assert 'native_request_wall_seconds' not in repetition
                assert record['rc'] == 1 and record['stdout'] == ''
                assert record['stderr'] == 'native_request: invalid or inconsistent native_request_wall_seconds\n', record['stderr']
                CHECKS.append(dict(label=label, missing_native_field_rejected=True, verified=True))
            case unexpected:
                raise AssertionError(unexpected)
    except (AssertionError, KeyError, ValueError) as error:
        FAILURES.append(dict(label=label, error=str(error)))
    save('cli/' + label + '.json', record)
save('results.json', RESULTS)
save('independent-checks.json', CHECKS)
observe('after')
after = {base: snapshot(pathlib.Path(base)) for base in before}
save('sources-after.json', after)
save('collector-after.json', snapshot(ROOT / 'collector'))
assert before == after
assert code_before == snapshot(ROOT / 'collector')
by_label = {entry['label']: entry for entry in RESULTS}
assert by_label['units-before']['stdout'] == by_label['units-after']['stdout']
assert all(by_label['health-' + phase]['rc'] == 0 and '200 OK' in by_label['health-' + phase]['stdout']
           for phase in ('before', 'after'))
save('results.json', RESULTS)
save('failures.json', FAILURES)
summary = dict(ninfer_verified=sum('total' in item for item in CHECKS),
               ours_missing_native_rejections=sum('missing_native_field_rejected' in item for item in CHECKS),
               excluded_warmup_trials=245, failures=len(FAILURES),
               unchanged_files={base: len(files) for base, files in before.items()},
               collector_files_unchanged=len(code_before),
               association='supplied/corroborated only; no proved trial/server or token identity',
               cross_engine_qualified=False, new_inference_runs=0, performance_claim=False)
save('summary.json', summary)
print(json.dumps(summary, indent=2))
assert len(CHECKS) == 297 and not FAILURES
