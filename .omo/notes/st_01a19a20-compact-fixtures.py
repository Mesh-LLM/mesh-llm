import json
from pathlib import Path
import subprocess
import tempfile

source = Path('.omo/notes/current-evidence-status.sh').read_text()
candidate = Path('.omo/notes/st_01a19a20-compact-candidate.sh').read_text()

def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value)

def run(script, rt, *args):
    return json.loads(subprocess.check_output(['bash', str(script), *args, str(rt)]))

with tempfile.TemporaryDirectory(prefix='compact-qa-', dir='.omo/notes') as tmp:
    root = Path(tmp).resolve()
    rt, data = root / 'rt', root / 'data'
    rt.mkdir(); data.mkdir()
    original, changed = root / 'original.sh', root / 'changed.sh'
    original.write_text(source.replace('/data/parity4-evidence-20261025', str(data)))
    changed.write_text(candidate.replace('/data/parity4-evidence-20261025', str(data)))
    for state in ('pending', 'partial', 'failed'):
        if state == 'partial':
            for n in (9, 10):
                put(data / f'attention-quality-d712954489/r{n}-comparison.json', json.dumps({
                    'verdict': 'PASS', 'score_record_repeatable': True,
                    'overall': {'nll_relative_increase': 0.0001}}))
            put(data / 'gdn-sanitizers-cli-fixed-61d5e2a4f1/9-memcheck.json', '{}')
            put(data / 'fresh-parity-d712-20261102/parity-run/attempts/0000/status.json',
                '{"job_index":0,"success":true,"exit_code":0,"process_id":2,"status":"done"}')
            put(rt / 'evidence/reference-token-observation-20261102/observation.json',
                '{"observer_complete":true,"tokens_match_candidate":true,"scoring_completed":false}')
        if state == 'failed':
            put(rt / 'evidence/qk-device-gates-d712-address-v4-20261102/runner.exit-code', '7\n')
            put(rt / 'evidence/qk-device-gates-d712-address-v4-20261102/dual.json', '{"all_passed":false}')
            put(data / 'fresh-parity-d712-20261102/parity-run/parity.json', '{"verdict":"FAIL","complete":false}')
            put(data / 'fresh-parity-d712-20261102/parity-run/attempts/0001/status.json', 'invalid')
        full = run(changed, rt)
        assert full == run(original, rt), 'default output changed'
        compact = run(changed, rt, '--compact')
        assert compact['schema'] == full['schema'] and compact['note'] == full['note']
        for name, item in full['roots'].items():
            small = compact['roots'][name]
            assert small['status'] == item['status']
            for key in ('comparisons_passed', 'finished_process_receipts', 'failed_process_receipts', 'invalid_process_receipts', 'valid_json_reports'):
                if key in item:
                    assert small[key] == item[key]
            if 'rows' in item:
                assert small['rows'] == {k: {a: b for a, b in v.items() if a not in ('exists', 'mtime')} for k, v in item['rows'].items() if v['exists']}
            for key in ('runner_status', 'parity_report', 'wrapper_parity_report'):
                if key in item and item[key]['exists']:
                    assert small[key] == {a: b for a, b in item[key].items() if a not in ('exists', 'mtime')}
                else:
                    assert key not in small
            if 'reports' in item:
                expected = {k: {a: b for a, b in v.items() if a not in ('exists', 'mtime')} for k, v in item['reports'].items() if v['exists']}
                assert small.get('reports', {}) == expected
            if 'exit_fields' in item:
                assert small.get('exit_codes', {}) == {k: v['exit_code'] for k, v in item['exit_fields'].items() if v['file']['exists']}
            assert 'root' not in small and 'exit_fields' not in small
        assert len(json.dumps(compact)) < len(json.dumps(full))
        print(f'PASS {state}: compact fields match parsed full output; default unchanged; compact smaller')
    invalid = subprocess.run(['bash', str(changed), '--compact', '--unknown'], capture_output=True)
    assert invalid.returncode == 2
    print('PASS unknown option rejected')
