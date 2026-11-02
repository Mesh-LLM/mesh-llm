import json
from pathlib import Path
import subprocess
import tempfile

script = Path('.omo/notes/st_01a19a20-status-candidate.sh').resolve()

def invoke(rt, data):
    fixture_script = data.parent / 'fixture-script.sh'
    fixture_script.write_text(script.read_text().replace('/data/parity4-evidence-20261025', str(data)))
    return json.loads(subprocess.check_output(['bash', str(fixture_script), str(rt)]))['roots']

def put(p, s):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(s)

with tempfile.TemporaryDirectory(prefix='status-fixtures-', dir='.omo/notes') as temp:
    root = Path(temp).resolve()
    rt, data = root / 'rt', root / 'data'
    rt.mkdir(); data.mkdir()
    r = invoke(rt, data)
    assert r['matrix']['status'] == r['attention_quality']['status'] == 'pending'
    assert r['trace_bf16_off']['status'] == 'pending'
    print('PASS missing roots remain pending')
    q = data / 'attention-quality-d712954489'
    for n in (9, 10):
        put(q / f'r{n}-comparison.json', json.dumps({'verdict': 'PASS', 'score_record_repeatable': True, 'overall': {'nll_relative_increase': 0.0001}}))
    a = data / 'fresh-parity-d712-20261102/parity-run/attempts'
    put(a / '0000/status.json', '{"job_index":0,"success":true,"exit_code":0,"process_id":1,"status":"exit status: 0"}')
    (a / '0001').mkdir()
    r = invoke(rt, data)
    assert r['attention_quality']['status'] == 'partial' and r['attention_quality']['comparisons_passed'] == 2
    assert r['matrix']['status'] == 'partial' and r['matrix']['finished_process_receipts'] == 1
    print('PASS partial quality and active matrix count actual finished status files')
    put(q / 'r11-comparison.json', '{"verdict":"PASS","score_record_repeatable":true,"overall":{"nll_relative_increase":NaN}}')
    put(a / '0001/status.json', '{"job_index":1,"success":false,"exit_code":1,"process_id":2,"status":"exit status: 1"}')
    put(a / '0490/status.json', '{"job_index":490,"success":true}')
    put(rt / 'evidence/current-extra-operators-d712-20261102/runner.exit-code', '7\n')
    r = invoke(rt, data)
    assert r['attention_quality']['status'] == 'partial' and not r['attention_quality']['rows']['11']['valid_object']
    assert r['matrix']['status'] == 'failed' and r['matrix']['finished_process_receipts'] == 2
    assert r['extra_operators']['status'] == 'failed'
    print('PASS invalid JSON, failed exits, and 490 cap')
    put(q / 'r11-comparison.json', json.dumps({'verdict': 'PASS', 'score_record_repeatable': True, 'overall': {'nll_relative_increase': 0.0003}}))
    put(rt / 'evidence/reference-token-observation-20261102/runner.exit-code', '0\n')
    put(data / 'fresh-parity-d712-20261102/parity-run/parity.json', '{"complete":false,"verdict":"INCOMPLETE"}')
    r = invoke(rt, data)
    assert r['attention_quality']['status'] == 'completed'
    assert r['token_observation']['status'] == 'completed'
    assert r['matrix']['status'] == 'failed'
    print('PASS three quality comparisons and wrapper completion are scoped; failed matrix remains failed')
    put(q / 'r11-comparison.json', '{"verdict":"PASS","verdict":"FAIL"}')
    assert invoke(rt, data)['attention_quality']['status'] == 'partial'
    print('PASS duplicate JSON keys rejected')
    put(q / 'r11-comparison.json', '{"verdict":"PASS","ignored":1e999}')
    assert not invoke(rt, data)['attention_quality']['rows']['11']['valid_object']
    print('PASS overflowed JSON number rejected')

    gdn = data / 'gdn-sanitizers-cli-fixed-61d5e2a4f1'
    put(gdn / '9-memcheck.json', '{"completed":true}')
    put(data / 'gdn-timing-cli-fixed-61d5e2a4f1/bf16-9-0-comparison.json', '{}')
    put(data / 'gdn-producer-cli-fixed-61d5e2a4f1/default-6.json', '{}')
    put(data / 'attention-safety-d712954489/fused-on-r9-memcheck-routes.json', '{}')
    put(data / 'attention-timing-d712954489/bf16-r9-p0-comparison.json', '{}')
    obs = rt / 'evidence/reference-token-observation-20261102/observation.json'
    put(obs, json.dumps({'observer_complete': True, 'tokens_match_candidate': True,
                         'inferior_terminated': True, 'scoring_completed': False,
                         'entered_calls': 4, 'completed_calls': 4, 'streams': ['secret-must-not-appear']}))
    dual = rt / 'evidence/qk-device-gates-d712-address-v4-20261102/dual.json'
    put(dual, json.dumps({'all_passed': True, 'large': 'x' * (1048576 + 100)}))
    r = invoke(rt, data)
    for key in ('gdn_safety', 'gdn_timing', 'gdn_producer', 'attention_safety', 'attention_timing'):
        assert r[key]['valid_json_reports'] == 1 and r[key]['status'] == 'partial'
    observation = r['token_observation']['reports']['observation.json']
    assert observation['observer_complete'] is True and observation['tokens_match_candidate'] is True
    assert observation['scoring_completed'] is False and observation['completed_calls'] == 4
    assert 'secret-must-not-appear' not in json.dumps(r)
    assert r['qk_device']['reports']['dual.json']['all_passed'] is True
    print('PASS fixed GDN roots, report counts, observation fields, and >1 MiB dual report')
    put(dual, json.dumps({'all_passed': True, 'large': 'x' * (8 * 1048576)}))
    assert not invoke(rt, data)['qk_device']['reports']['dual.json']['valid_object']
    print('PASS dual report above 8 MiB rejected')
    put(a / '0001/status.json', 'malformed')
    put(data / 'fresh-parity-d712-20261102/parity-run/parity.json', '{"complete":true,"verdict":"PASS"}')
    r = invoke(rt, data)
    assert r['matrix']['invalid_process_receipts'] == 1 and r['matrix']['status'] == 'partial'
    print('PASS corrupt matrix receipt prevents completed status even with PASS report')
    for i in range(490):
        put(a / f'{i:04}/status.json', json.dumps({'job_index': i, 'success': True, 'exit_code': 0,
                                                   'process_id': i + 1, 'status': 'exit status: 0'}))
    put(data / 'fresh-parity-d712-20261102/parity-run/parity.json', '{"complete":false,"verdict":"INCOMPLETE"}')
    r = invoke(rt, data)
    assert r['matrix']['status'] == 'partial' and r['matrix']['finished_process_receipts'] == 490
    print('PASS full 490-receipt collection-only matrix stays partial')
