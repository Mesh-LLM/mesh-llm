# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# How to run: python3 -B audit.py FRESH_QA_ROOT
import json
import math
import pathlib
import sys
import collections

root = pathlib.Path(sys.argv[1])
results = json.loads((root / 'results.json').read_text())
coverage = json.loads((root / 'coverage.json').read_text())
checks = []
sse_checks = []
for result in results:
    argv = result['argv']
    if '--report' not in argv or not result['label'].startswith('ours-'):
        continue
    raw = json.loads(pathlib.Path(argv[argv.index('--report') + 1]).read_text())
    if 'repetitions' not in raw or 'committed_output_timing' not in raw['repetitions'][0]:
        continue
    rep = raw['repetitions'][0]
    actual = len(rep['generated_token_ids'])
    timing = rep['committed_output_timing']
    assert timing['output_tokens'] == actual
    if actual == 1:
        assert timing['wall_seconds'] == 0 and timing['tokens_per_second'] is None
    else:
        assert math.isclose(timing['tokens_per_second'], (actual - 1) / timing['wall_seconds'], rel_tol=1e-9)
    if result['rc'] == 0:
        normalized = json.loads(result['stdout'])
        assert normalized['wall_seconds'] == timing['wall_seconds']
        assert normalized['commit_groups'] == timing['commit_groups']
        assert normalized['engine'] == 'ours'
    checks.append(result['label'])
for result in results:
    if not result['label'].startswith('ninfer-'):
        continue
    argv = result['argv']
    trial = json.loads(pathlib.Path(argv[argv.index('--trial') + 1]).read_text())
    raw = trial['observation']
    terminal_seen = False
    timing_records = 0
    finish_positions = []
    for position, record in enumerate(raw['records']):
        data = record['data']
        for choice in data.get('choices', []):
            delta = choice['delta']
            assert not terminal_seen or not any(delta.get(key) for key in ('content', 'reasoning_content', 'tool_calls'))
            if choice['finish_reason'] is not None:
                assert choice['finish_reason'] == raw['finish_reason']
                finish_positions.append(position)
        if 'timings' in data:
            terminal_seen = True
            timing_records += 1
            timing_position = position
    assert timing_records == 1
    sse_checks.append(dict(label=result['label'], timing_position=timing_position,
                          finish_positions=finish_positions, record_count=len(raw['records'])))
    if result['rc'] == 0:
        normalized = json.loads(result['stdout'])
        assert normalized['wall_seconds'] == raw['timings']['predicted_ms'] / 1000
        assert normalized['commit_groups'] is None
        assert normalized['engine'] == 'ninfer'
    checks.append(result['label'])
assert len(checks) == 297
audit = dict(raw_timing_checks=len(checks), normalized_wall_and_commit_checks=297,
             singleton_null_rate_checks=4, ours_mode_graph_kv_rc=
             {str(key): value for key, value in collections.Counter(
                 (case['mode'], case['graph_requested'], case['kv'], case['rc'])
                 for case in coverage['ours']).items()},
             observed_graph_modes=dict(collections.Counter(
                 case['decode_graph']['mode'] for case in coverage['ours'])),
             short_eos=[case for case in coverage['ours'] if case['fixture'] == 'tokens-eos-short'],
             chunked_prompts=[dict(tag=case['tag'], prompt_tokens=8192, max_rows=case['max_rows'])
                              for case in coverage['ours'] if case['fixture'] == 'pg19-8k'])
(root / 'raw-audit.json').write_text(json.dumps(audit, indent=2) + '\n')
(root / 'sse-audit.json').write_text(json.dumps(sse_checks, indent=2) + '\n')
print(json.dumps(audit))
