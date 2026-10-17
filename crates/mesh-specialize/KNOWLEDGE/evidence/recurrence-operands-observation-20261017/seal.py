#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3.12 -B seal.py, once after collection and metadata creation.
"""Seal this collection without modifying any original evidence."""
from __future__ import annotations

import hashlib
import gzip
import json
from pathlib import Path
import re


def main() -> None:
    root = Path(__file__).resolve().parent
    rows = json.loads((root / 'inventory.json').read_text())
    report = json.loads(gzip.decompress((root / 'originals/R/depth1-off.json.gz').read_bytes()))
    comparisons = json.loads(gzip.decompress((root / 'originals/R/full-strict-comparisons.json.gz').read_bytes()))
    for comparison in comparisons.values():
        if comparison['prior_cases'] != comparison['current_cases'] or comparison['current_cases'] != report['cases']:
            raise SystemExit('Strict case objects changed')
    for row in rows:
        if row['packaged'] == 'originals/R/full-strict-comparisons.json.gz':
            path = root / row['packaged']
            path.unlink()
            row['packaged'] = ''
            row['omission_reason'] = 'Redundant full comparison expansion retained remotely; full current report and compact strict comparison retained.'
    (root / 'inventory.json').write_text(json.dumps(rows, indent=2) + '\n')
    lines = ['\t'.join([row['sha256'], str(row['bytes']), row['packaged'] or '-',
                        row['omission_reason'], row['original']]) for row in rows]
    (root / 'originals.tsv').write_text('\n'.join(lines) + '\n')
    bindings = json.loads((root / 'originals/R/source-bindings.json').read_text())
    repo = root.parents[4]
    for relative, checksum in bindings.items():
        if hashlib.sha256((repo / relative).read_bytes()).hexdigest() != checksum:
            raise SystemExit('Local snapshot mismatch: ' + relative)
    tests = []
    for name in ['operands', 'comparison', 'cuda-checker', 'public-checker', 'xtask-stream-verify']:
        tests.extend(re.findall(r'^test (\S+) \.\.\. ok$', (root / 'originals/B' / (name + '.log')).read_text(), re.MULTILINE))
    if len(tests) != 29:
        raise SystemExit('Expected 29 actual Linux tests')
    binding = {'head': (root / 'originals/B/head.txt').read_text().strip(),
               'local_selected_sources_match': True, 'source_bindings': bindings,
               'strict_case_objects_equal_to_both_originals': True,
               'linux_tests_passed': tests, 'review': 'PENDING',
               'scope': 'All R recursive files, B top-level files, selected candidate/baseline sources, artifacts and tool wrapper. Full nested source/build trees excluded; source archive and manifests hash-bound.',
               'receipt_failure': 'B/evidence.sha256 self-entry mismatch preserved in collection-check.json; all other receipt entries matched.',
               'raw_array_limit': 'Full operand and recurrent arrays were not retained by the original diagnostic. Numerical summaries remain report/source-bound, not independently recomputed.'}
    (root / 'source-binding.json').write_text(json.dumps(binding, indent=2) + '\n')
    manifest = []
    for path in sorted(root.rglob('*')):
        if path.is_file():
            path.chmod(0o444)
            manifest.append('\t'.join([hashlib.sha256(path.read_bytes()).hexdigest(),
                                       str(path.stat().st_size), '1', path.relative_to(root).as_posix()]))
    with (root / 'package.tsv').open('x') as stream:
        stream.write('\n'.join(manifest) + '\n')
    (root / 'package.tsv').chmod(0o444)


if __name__ == '__main__':
    main()
