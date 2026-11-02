#!/usr/bin/env bash
# Read-only, bounded snapshot of the fixed current evidence roots.
set -euo pipefail
compact=0
if [[ ${1:-} == --compact ]]; then compact=1; shift; fi
[[ $# -le 1 && ${1:-} != --* ]] || { printf 'usage: %s [--compact] [RT]\n' "$0" >&2; exit 2; }
exec python3 - "${1:-/home/ndizazzo/dev/mesh/worktrees/parity4-20261025}" "/data/parity4-evidence-20261025" "$compact" <<'PY'
import json
import math
import re
import sys
from pathlib import Path

rt, data = map(Path, sys.argv[1:3])
compact = sys.argv[3] == "1"
MAX_JSON = 8 * 1048576

def meta(p):
    try:
        s = p.lstat()
        return {'exists': True, 'mtime': s.st_mtime}
    except FileNotFoundError:
        return {'exists': False, 'mtime': None}
    except OSError:
        return {'exists': None, 'mtime': None}

def pairs(items):
    result = {}
    for k, v in items:
        if k in result:
            raise ValueError('duplicate key')
        result[k] = v
    return result

def finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError('non-finite number')
    return value

def read_json(p):
    try:
        if p.is_symlink() or not p.is_file() or p.stat().st_size > MAX_JSON:
            return None
        with p.open('rb') as f:
            return json.load(f, object_pairs_hook=pairs, parse_float=finite_float,
                             parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
    except (OSError, ValueError, UnicodeError, RecursionError):
        return None

def exit_code(p):
    try:
        if p.is_symlink() or not p.is_file() or p.stat().st_size > 32:
            return None
        text = p.read_text().strip()
        return int(text) if re.fullmatch(r'-?\d{1,3}', text) else None
    except (OSError, UnicodeError):
        return None

def report(p):
    m = meta(p)
    obj = read_json(p)
    m['valid_object'] = isinstance(obj, dict)
    if isinstance(obj, dict):
        for key in ('complete', 'completed', 'all_passed', 'verdict', 'exit_code', 'success',
                    'observer_complete', 'tokens_match_candidate', 'inferior_terminated',
                    'scoring_completed', 'entered_calls', 'completed_calls'):
            value = obj.get(key)
            if type(value) in (bool, int) or (key == 'verdict' and value in ('PASS', 'FAIL', 'INCOMPLETE')):
                m[key] = value
    return m

def quality(root):
    rows = {}
    for n in (9, 10, 11):
        p = root / f'r{n}-comparison.json'
        obj = read_json(p)
        info = report(p)
        if isinstance(obj, dict):
            overall = obj.get('overall')
            if isinstance(overall, dict):
                v = overall.get('nll_relative_increase')
                if type(v) in (int, float) and math.isfinite(v):
                    info['nll_relative_increase'] = v
            info['score_record_repeatable'] = obj.get('score_record_repeatable') is True
        rows[str(n)] = info
    passed = sum(x.get('verdict') == 'PASS' and x.get('score_record_repeatable') is True and
                 'nll_relative_increase' in x and x['nll_relative_increase'] <= .001 for x in rows.values())
    failed = any(x.get('verdict') == 'FAIL' or (x.get('verdict') == 'PASS' and
                 (x.get('score_record_repeatable') is not True or
                  ('nll_relative_increase' in x and x['nll_relative_increase'] > .001))) for x in rows.values())
    return {'root': meta(root), 'status': 'failed' if failed else 'completed' if passed == 3 else
            'partial' if meta(root)['exists'] else 'pending', 'comparisons_passed': passed, 'rows': rows}

def simple_root(root, reports=()):
    m = meta(root)
    exits = {name: {'file': meta(root / name), 'exit_code': exit_code(root / name)}
             for name in ('runner.exit-code', 'postcheck.exit-code', 'exit-code.txt')}
    reps = {name: report(root / name) for name in reports}
    codes = [x['exit_code'] for x in exits.values() if x['exit_code'] is not None]
    failed = any(x != 0 for x in codes) or any(
        x.get('all_passed') is False or x.get('verdict') == 'FAIL' for x in reps.values())
    # A zero wrapper exit proves process completion only, not a quality or safety verdict.
    status = 'failed' if failed else 'completed' if exits['runner.exit-code']['exit_code'] == 0 else 'partial' if m['exists'] else 'pending'
    return {'root': m, 'status': status, 'exit_fields': exits, 'reports': reps}

def matrix(root):
    out = root / 'parity-run'
    status = report(out / 'runner-status.json')
    parity = report(out / 'parity.json')
    wrapper = report(root / 'parity.json')
    attempts = out / 'attempts'
    count = failures = invalid = 0
    # Only canonical four-digit job directories and at most 490 slots; no recursive walk.
    for i in range(490):
        p = attempts / f'{i:04}' / 'status.json'
        if not meta(p)['exists']:
            continue
        r = read_json(p)
        if (not isinstance(r, dict) or r.get('job_index') != i or type(r.get('success')) is not bool
                or type(r.get('process_id')) is not int or not isinstance(r.get('status'), str)):
            invalid += 1
        else:
            count += 1
            failures += r['success'] is False
    state = ('failed' if failures or parity.get('verdict') == 'FAIL' or wrapper.get('verdict') == 'FAIL'
             else 'completed' if not invalid and parity.get('complete') is True and parity.get('verdict') == 'PASS' else
             'partial' if meta(out)['exists'] or meta(root / 'parity.json')['exists'] else 'pending')
    return {'root': meta(root), 'status': state, 'runner_status': status, 'parity_report': parity,
            'wrapper_parity_report': wrapper, 'finished_process_receipts': count,
            'failed_process_receipts': failures, 'invalid_process_receipts': invalid, 'receipt_cap': 490}

roots = {
    'attention_quality': quality(data / 'attention-quality-d712954489'),
    'attention_safety': simple_root(data / 'attention-safety-d712954489'),
    'attention_timing': simple_root(data / 'attention-timing-d712954489'),
    'matrix': matrix(data / 'fresh-parity-d712-20261102'),
}
for name, directory in (('safety', 'sanitizers'), ('timing', 'timing'), ('producer', 'producer')):
    roots['gdn_' + name] = simple_root(data / f'gdn-{directory}-cli-fixed-61d5e2a4f1')
for name, directory, reports in (
    ('identity', 'default-identity-2047-d712-20261102', ('native/summary.json', 'native/case-0000.json')),
    ('token_observation', 'reference-token-observation-20261102', ('observation.json',)),
    ('qk_device', 'qk-device-gates-d712-address-v4-20261102', ('dual.json',)),
    ('extra_operators', 'current-extra-operators-d712-20261102', ()),
    ('pinned_reference', 'pinned-reference-quality-current-20261102', ()),
):
    roots[name] = simple_root(rt / 'evidence' / directory, reports)
# These launchers lack an overall exit receipt; report counts do not establish completion.
def count_reports(root, names):
    return sum(read_json(root / name) is not None for name in names)

attention_safety = (f'fused-{f}-r{n}-{tool}-routes.json' for f in ('off', 'on')
                    for n in (9, 10, 11, 8, 12)
                    for tool in (('memcheck',) if n in (8, 12) else ('memcheck', 'synccheck', 'racecheck')))
attention_timing = (f'{kv}-r{n}-p{pair}-comparison.json' for kv in ('bf16', 'fp8')
                    for n in (9, 10, 11, 8, 12) for pair in range(3))
gdn_safety = (f'{n}-{tool}.json' for n in (9, 10, 6, 7, 8) for tool in ('memcheck', 'synccheck', 'racecheck'))
gdn_timing = (f'{kv}-{n}-{pair}-comparison.json' for kv in ('bf16', 'fp8')
              for n in (9, 10, 6, 7, 8, 5, 11) for pair in range(3))
gdn_producer = (f'{scenario}-{n}.json' for scenario in ('default', 'separate', 'verify_off', 'quant_off', 'legacy_norm', 'disabled')
                for n in (6, 8, 9, 10))
for key, root, names in (
    ('attention_safety', data / 'attention-safety-d712954489', attention_safety),
    ('attention_timing', data / 'attention-timing-d712954489', attention_timing),
    ('gdn_safety', data / 'gdn-sanitizers-cli-fixed-61d5e2a4f1', gdn_safety),
    ('gdn_timing', data / 'gdn-timing-cli-fixed-61d5e2a4f1', gdn_timing),
    ('gdn_producer', data / 'gdn-producer-cli-fixed-61d5e2a4f1', gdn_producer),
):
    roots[key]['valid_json_reports'] = count_reports(root, names)
    roots[key]['completion_note'] = 'Launcher writes no overall exit receipt; report count is not completion.'
for kv in ('bf16', 'fp8'):
    for graph in ('off', 'auto'):
        name = f'racecheck-trace-d712-{kv}-{graph}-20261102-home'
        roots[f'trace_{kv}_{graph}'] = simple_root(rt / 'evidence' / name, ('trace-native/summary.json',))
if compact:
    def compact_report(value):
        return {k: v for k, v in value.items() if k not in ('exists', 'mtime')}

    for name, item in roots.items():
        result = {k: v for k, v in item.items() if k in (
            'status', 'comparisons_passed', 'finished_process_receipts',
            'failed_process_receipts', 'invalid_process_receipts', 'valid_json_reports')}
        if 'rows' in item:
            result['rows'] = {k: compact_report(v) for k, v in item['rows'].items() if v['exists']}
        for key in ('runner_status', 'parity_report', 'wrapper_parity_report'):
            if key in item and item[key]['exists']:
                result[key] = compact_report(item[key])
        if 'reports' in item:
            reports = {k: compact_report(v) for k, v in item['reports'].items() if v['exists']}
            if reports:
                result['reports'] = reports
        if 'exit_fields' in item:
            exits = {k: v['exit_code'] for k, v in item['exit_fields'].items() if v['file']['exists']}
            if exits:
                result['exit_codes'] = exits
        roots[name] = result
print(json.dumps({'schema': 'current-evidence-status-v1', 'roots': roots,
                  'note': 'Process completion is not qualification; pending includes absent wait directories.'},
                 indent=2, allow_nan=False))
PY
