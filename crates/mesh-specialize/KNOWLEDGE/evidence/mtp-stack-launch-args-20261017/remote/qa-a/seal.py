# /// script
# requires-python = ">=3.12"
# dependencies = ["pydantic>=2,<3"]
# ///
# How to run: python3 seal.py ROOT
import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

root = Path(sys.argv[1])
out = root / 'qa-a'
sys.path.insert(0, str(out))
from checker import pair, plans, structural

source_results = []
for side in ('baseline', 'candidate'):
    manifest = json.loads((root / f'{side}-inputs.json').read_text())
    for name, digest in manifest.items():
        assert hashlib.sha256((root / side / name).read_bytes()).hexdigest() == digest, (side, name)
    source_results.append({'side': side, 'files_checked': len(manifest), 'status': 'PASS'})
(out / 'source-postcheck.json').write_text(json.dumps(source_results, indent=2))
processes = subprocess.check_output(['ps', '-eo', 'pid,pgid,comm'], text=True)
owned = set((out / 'owned-pgids.txt').read_text().split())
remaining = [line for line in processes.splitlines()[1:] if line.split()[1] in owned]
assert not remaining, remaining
(out / 'owned-cleanup-proof.json').write_text(json.dumps({'groups': sorted(owned), 'remaining': remaining, 'status': 'PASS'}, indent=2))
checks = []
for plan in plans(out):
    pair(out, plan.tag)
    for side in ('baseline', 'candidate'):
        stem = out / 'raw' / f'{plan.tag}-{side}'
        assert stem.with_suffix('.argv').is_file() and stem.with_suffix('.env').is_file() and stem.with_suffix('.log').is_file()
        checks.append(json.loads((out / 'checks' / f'{plan.tag}.json').read_text()))
sample = json.loads(next((out / 'raw').glob('*-baseline.json')).read_text())['repetitions'][0]
for field in ('generated_token_ids', 'final_cursor_past'):
    altered = copy.deepcopy(sample)
    if field == 'generated_token_ids':
        altered[field][0] += 1
    else:
        altered[field] += 1
    assert structural(sample) != structural(altered)
for field in ('accepted_per_round', 'draft_token_mode', 'discarded_after_stop', 'fold_rows', 'verify_argmax_chain_equal'):
    altered = copy.deepcopy(sample)
    altered['speculation'][field] = 'negative-mutation'
    assert structural(sample) != structural(altered)
altered = copy.deepcopy(sample)
altered['decode_total_seconds'] += 1
assert structural(sample) == structural(altered)
(out / 'checker-mutation-selftest.json').write_text(json.dumps({'non_timing_mutations_rejected': 7, 'timing_only_mutation_ignored': True}))
mode_counts = {}
for check in checks[::2]:
    mode = check['plan']['mode']
    mode_counts[mode] = mode_counts.get(mode, 0) + 1
(out / 'mode-coverage.json').write_text(json.dumps(mode_counts, indent=2))
gate = json.loads((out / 'gate.json').read_text())
summary = {'identity': json.loads((out / 'result.json').read_text()), 'gate': gate,
           'source_postcheck': source_results, 'owned_groups_remaining': remaining,
           'mode_pairs_all_phases': mode_counts,
           'known_baseline_failures': '13 Linux Clippy errors and broad validation import errors retained separately, not rerun or fixed',
           'prior_blocker': 'Previous session stopped with zero GPU calls because mode receipt was missing; originals preserved. This paired rebuild adds only the common receipt field.',
           'qa_attempt1': 'Checker schema KeyError on eager graph counters after six calls; raw calls reused after exact off-mode schema correction, no extra calls.',
           'limits': 'No sanitizer, quality, arbitrary-state or arithmetic proof. Graphs and ABI behavior exercised only by the bounded matrix. No speed gain supported.'}
(out / 'final-summary.json').write_text(json.dumps(summary, indent=2))
paths = [path for path in out.rglob('*') if path.is_file() and path.name != 'SHA256SUMS' and '__pycache__' not in str(path)]
(out / 'SHA256SUMS').write_text(''.join(f'{hashlib.sha256(path.read_bytes()).hexdigest()}  {path}\n' for path in sorted(paths)))
print(json.dumps(summary, indent=2))
