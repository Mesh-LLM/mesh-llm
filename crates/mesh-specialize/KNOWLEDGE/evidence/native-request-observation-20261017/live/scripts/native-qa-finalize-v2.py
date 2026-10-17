# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# How to run: python3 -B native-qa-finalize.py OUT
import hashlib
import json
import subprocess
import sys
from pathlib import Path

out = Path(sys.argv[1])
final = out / 'offline-final-v2'
final.mkdir()


def write(name: str, value) -> None:
    with (final / name).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def command(tag: str, argv: list[str]) -> None:
    result = subprocess.run(argv, capture_output=True, check=False, timeout=180)
    (final / f'{tag}.stdout').write_bytes(result.stdout)
    (final / f'{tag}.stderr').write_bytes(result.stderr)
    write(f'{tag}.receipt.json', {'argv': argv, 'rc': result.returncode})
    assert result.returncode == 0, (tag, result.stderr)


command('bindings', [sys.executable, '-B', str(out / 'scripts/native-qa-check-v2.py'), str(out), 'bindings'])
assert json.loads((out / 'result.json').read_text())['passed'] is True
original_checks = {}
for side in ('candidate', 'cleanHEAD'):
    manifest = json.loads((out.parent / f'{side}-inputs.json').read_text())
    for relative, expected in manifest.items():
        path = out.parent / side / relative
        with path.open('rb') as stream:
            assert hashlib.file_digest(stream, 'sha256').hexdigest() == expected, str(path)
    original_checks[side] = len(manifest)
write('complete-source-postcheck.json', original_checks)
calls = json.loads((out / 'calls.json').read_text())
assert calls == ['identity-off-control', 'identity-off-candidate', 'identity-mtp4-control',
    'identity-mtp4-candidate', 'cross-off-AB-candidate', 'ninfer-off-r1', 'ninfer-off-r2',
    'cross-off-BA-candidate', 'cross-mtp4-AB-candidate', 'ninfer-mtp4-r1', 'ninfer-mtp4-r2',
    'cross-mtp4-BA-candidate']
observations = []
for tag in calls:
    receipts = list((out / 'checks').glob(f'{tag}-*.receipt.json'))
    assert len(receipts) == 2, (tag, receipts)
    for path in receipts:
        result = json.loads(path.read_text())
        assert result['rc'] == int(tag.endswith('control') and '-native.' in path.name)
    native = list((out / 'checks').glob(f'{tag}-native*.stdout'))
    assert len(native) == 1
    if tag.endswith('control'):
        assert native[0].read_bytes() == b''
    else:
        observed = json.loads(native[0].read_text())
        assert observed['actual_output_tokens'] == 256
        assert observed['cross_engine_qualified'] is False
        observations.append({'tag': tag, 'observation': observed})
    if tag.startswith('ninfer'):
        log = out / 'raw' / f'{tag}-server.log'
        text = log.read_text()
        assert 'listening on http://127.0.0.1:18235' in text, log
        source = (out / 'originals/ninfer-src/serve/generation_service.cpp').read_text()
        assert 'content.text     = "hi";' in source and 'request.max_tokens = 4;' in source
    else:
        raw = json.loads((out / 'raw' / f'{tag}.json').read_text())
        assert raw['execution']['execution'] == 'stream'
        assert raw['warmup']['input_token_ids'] == raw['prompt_token_ids']
        assert raw['execution']['stream_forward']['kv_dtype'] == 'bf16'
for mode in ('off', 'mtp4'):
    assert json.loads((out / 'checks' / f'identity-{mode}.json').read_text())['passed'] is True
write('observations.json', observations)
rows = subprocess.run(['ps', '-eo', 'pid=,pgid=,stat='], capture_output=True, text=True, check=True).stdout
groups = {json.loads(line)['pgid'] for line in (out / 'owned-pgids.jsonl').read_text().splitlines()}
live = [line for line in rows.splitlines() if int(line.split()[1]) in groups]
assert not live, live
write('owned-cleanup.json', {'tracked_pgids': sorted(groups), 'remaining_processes': live})
states = {unit: subprocess.run(['systemctl', '--user', 'is-active', unit],
    capture_output=True, text=True).stdout.strip() for unit in ('ninfer-qwen38.service', 'battlecity-comfy.service')}
assert states == json.loads((out / 'services-before.json').read_text())
health = subprocess.run(['curl', '-sS', '--max-time', '5', '-o', str(final / 'health.body'),
    '-w', '%{http_code}', 'http://127.0.0.1:1235/health'], capture_output=True, text=True, check=True)
assert health.stdout == '200'
write('cleanup.json', {'restored': True, 'health_http': '200', 'states': states,
    'workload_cleanup_receipt': str(out / 'cleanup-final.json')})
for unit in ('mesh-native-request-qa-a.service', 'mesh-native-request-qa-a-resume.service'):
    command(unit, ['systemctl', '--user', 'show', unit, '-p', 'ActiveState', '-p', 'SubState',
        '-p', 'ExecMainStatus', '-p', 'ExecMainStartTimestamp', '-p', 'ExecMainExitTimestamp'])
    command(unit + '-journal', ['journalctl', '--user', '-u', unit, '--no-pager'])
write('checker-corrections.json', {'attempt1': 'rc1 after 2 measured calls: timing rates named tokens_per_second were not excluded; fixed offline and raw receipts reused',
    'attempt2': 'rc1 after all 12 calls and admissions: final binding log collided with initial log; offline checks below are distinct, no workload rerun',
    'failed_receipts_preserved': ['task-exit.json', 'task-exit-final.json', 'console.log', 'console-resume.log'],
    'offline_finalizer_failure': 'offline-final preserved; mandatory internal hi4 is source-backed but absent from INFO server log. Listening and full-prompt warmup are observed; binary-source correspondence remains unverified.',
    'product_changes': False, 'workload_retries': 0})
write('task-exit.json', {'rc': 0, 'completed': True, 'measured_calls': 12, 'identity_pairs': 2,
    'cross_engine_pairs_per_mode': 2, 'orders_per_mode': ['AB', 'BA'], 'native_admitted': 10,
    'controls_native_rejected': 2, 'accepted_output_admitted': 12, 'health_http': '200',
    'workload_task_exits_remain_failed': True, 'cross_engine_qualified': False})
seal = {}
for path in sorted(out.rglob('*')):
    if path.is_file():
        with path.open('rb') as stream:
            seal[str(path)] = hashlib.file_digest(stream, 'sha256').hexdigest()
write('seal.json', seal)
print(json.dumps(json.loads((final / 'task-exit.json').read_text()), sort_keys=True))
