# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# How to run: python3 -B native-qa-check.py OUT COMMAND [TAG MODE]
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import TypeAlias

Json: TypeAlias = None | bool | int | float | str | list['Json'] | dict[str, 'Json']
out = Path(sys.argv[1])
sys.path.insert(0, str(out / 'collector'))
from boundary import Source


def write(path: Path, value: Json) -> None:
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def cli(tag: str, command: list[str], expected_rc: int = 0) -> None:
    receipt = out / 'checks' / tag
    result = subprocess.run(command, capture_output=True, timeout=60, check=False)
    receipt.with_suffix('.stdout').write_bytes(result.stdout)
    receipt.with_suffix('.stderr').write_bytes(result.stderr)
    write(receipt.with_suffix('.receipt.json'), {'argv': command, 'rc': result.returncode,
        'stdout_sha256': hashlib.sha256(result.stdout).hexdigest(),
        'stderr_sha256': hashlib.sha256(result.stderr).hexdigest()})
    assert result.returncode == expected_rc, (tag, result.stderr)
    assert bool(result.stdout) == (expected_rc == 0)


def ours(tag: str, mode: str) -> None:
    report = out / 'raw' / f'{tag}.json'
    raw = json.loads(report.read_text())
    expected = out / 'frozen' / f'expect-ours-{mode}.json'
    repetition = raw['repetitions'][0]
    assert raw['prompt_token_ids'] == json.loads((out / 'frozen/inputs.json').read_text())[0]['tokens']
    assert len(repetition['generated_token_ids']) == 256
    args = ['ours', '--report', str(report), '--expect', str(expected)]
    cli(f'{tag}-accepted', [sys.executable, '-B', str(out / 'collector/collect.py'), *args])
    control = tag.endswith('control')
    cli(f'{tag}-native', [sys.executable, '-B', str(out / 'collector/native_request.py'), *args], int(control))
    if control:
        assert 'native_request_wall_seconds' not in repetition
        assert b'native_request_wall_seconds' in (out / 'checks' / f'{tag}-native.stderr').read_bytes()
    else:
        seconds = repetition['native_request_wall_seconds']
        assert math.isfinite(seconds) and seconds > 0
        assert seconds >= repetition['sequence_wall_seconds']
        if mode == 'mtp4':
            assert seconds == repetition['sequence_wall_seconds']


def structural(value: Json) -> Json:
    match value:
        case dict():
            return {key: structural(item) for key, item in value.items()
                if key != 'decode_intervals' and key != 'native_request_wall_seconds'
                and 'seconds' not in key and not key.endswith('_ms')}
        case list():
            return [structural(item) for item in value]
        case _:
            return value


def identity(mode: str) -> None:
    documents = [json.loads((out / 'raw' / f'identity-{mode}-{side}.json').read_text())
                 for side in ('control', 'candidate')]
    selected = [{key: document[key] for key in ('prompt_token_ids', 'repetitions', 'warmup')}
                for document in documents]
    assert structural(selected[0]) == structural(selected[1]), 'non-timing identity mismatch'
    write(out / 'checks' / f'identity-{mode}.json', {'passed': True,
        'compared': ['prompt_token_ids', 'all non-timing repetitions and warmup fields'],
        'ignored_only': ['native_request_wall_seconds', 'decode_intervals', '*seconds*', '*_ms'],
        'control_sha256': hashlib.sha256(json.dumps(structural(selected[0]), sort_keys=True).encode()).hexdigest(),
        'candidate_sha256': hashlib.sha256(json.dumps(structural(selected[1]), sort_keys=True).encode()).hexdigest()})


def ninfer_check(tag: str, mode: str) -> None:
    trial = out / 'raw' / tag / f'trial-pg19-512-rep{tag[-1]}.json'
    log = out / 'raw' / f'{tag}.requests.jsonl'
    mapping = out / 'frozen' / f'{tag}.map.json'
    events = [json.loads(line) for line in log.read_text().splitlines()]
    done = [event for event in events if event['event'] == 'request_done'
            and event['request']['requested_output_tokens'] == 256]
    assert len(done) == 1
    selected = done[0]
    assert selected['result']['completion_tokens'] == 256, 'short output/EOS: preserve, never retry'
    expected = {'mode': mode, 'kv': 'bf16', 'capacity': 40960, 'prompt_tokens': 512,
        'requested_output_tokens': 256, 'trial_id': f'pg19-512-rep{tag[-1]}',
        'request_id': selected['request']['request_id'], 'server_instance_id': selected['server_instance_id']}
    expectation = out / 'checks' / f'{tag}.expect.json'
    write(expectation, expected)
    args = ['ninfer', '--trial', str(trial), '--map', str(mapping), '--request-log', str(log),
            '--expect', str(expectation)]
    for name in ('collect', 'native_request'):
        cli(f'{tag}-{name}', [sys.executable, '-B', str(out / 'collector' / f'{name}.py'), *args])
    observed = json.loads((out / 'checks' / f'{tag}-native_request.stdout').read_text())
    timing = selected['timings_seconds']
    independent = timing['total'] - timing['prepare']
    assert observed['native_request_wall_seconds'] == independent > 0
    warm = [event for event in events if event['event'] == 'request_done'
            and event['request']['requested_output_tokens'] == {'off': 2, 'mtp4': 6}[mode]]
    assert len(warm) == 1
    assert warm[0]['result']['prompt_tokens'] == 512
    write(out / 'checks' / f'{tag}-independent.json', {'total': timing['total'],
        'prepare': timing['prepare'], 'independent_native_seconds': independent,
        'mandatory_hi4': 'pinned startup source and retained server log',
        'matching_full_prompt_warmup': True, 'supplied_join_not_token_id_proof': True})


match sys.argv[2]:
    case 'ours':
        ours(sys.argv[3], sys.argv[4])
    case 'identity':
        identity(sys.argv[3])
    case 'ninfer':
        ninfer_check(sys.argv[3], sys.argv[4])
    case 'bindings':
        for name in ('original-bindings.json', 'installed-bindings.json'):
            entries = json.loads((out / name).read_text())
            for path, expected in entries.items():
                with Path(path).open('rb') as stream:
                    assert hashlib.file_digest(stream, 'sha256').hexdigest() == expected, path
        print('all original and installed bindings match', flush=True)
    case 'summary':
        calls = json.loads((out / 'calls.json').read_text())
        assert len(calls) == 12
        write(out / 'result.json', {'passed': True, 'measured_calls': 12, 'identity_calls': 4,
            'diagnostic_samples': 8, 'candidate_cross_engine_samples': 4, 'ninfer_samples': 4,
            'pairs_per_mode': 2, 'orders': ['AB', 'BA'], 'actual_output_tokens_each': 256,
            'cross_engine_qualified': False, 'observations_only': True})
    case other:
        raise SystemExit(f'unknown check {other}')
