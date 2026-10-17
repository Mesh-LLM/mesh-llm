#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3.12 -B seal.py, only during initial package assembly.
"""Bind collected originals and package metadata without touching product files."""
from __future__ import annotations

import difflib
import hashlib
import json
from pathlib import Path
import re


def main() -> None:
    root = Path(__file__).resolve().parent
    inventory = json.loads((root / 'inventory.json').read_text())
    lines = []
    for row in inventory:
        lines.append('\t'.join([
            row['sha256'], str(row['bytes']), row['packaged'] or '-',
            row['omission_reason'], row['original'],
        ]))
    (root / 'originals.tsv').write_text('\n'.join(lines) + '\n')
    delta = []
    candidates = sorted((root / 'originals/candidate').rglob('*.rs'))
    for candidate in candidates:
        relative = candidate.relative_to(root / 'originals/candidate')
        baseline = root / 'originals/baseline' / relative
        before = baseline.read_text().splitlines(keepends=True) if baseline.exists() else []
        delta.extend(difflib.unified_diff(
            before, candidate.read_text().splitlines(keepends=True),
            fromfile='baseline/' + str(relative), tofile='candidate/' + str(relative),
        ))
    (root / 'diagnostic-only.patch').write_text(''.join(delta))
    source_rows = [row for row in inventory if row['packaged'].startswith(('originals/candidate/', 'originals/baseline/'))]
    local = root.parents[4]
    for row in source_rows:
        prefix = 'originals/candidate/'
        if row['packaged'].startswith(prefix):
            path = local / row['packaged'].removeprefix(prefix)
            if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
                raise SystemExit('Local diagnostic source differs: ' + str(path))
    tests = []
    for name in ['layer00-comparison', 'existing-cuda-checker', 'existing-public-checker', 'existing-package-checker', 'xtask-stream-verify']:
        log = (root / 'originals/B' / (name + '.log')).read_text()
        tests.extend(re.findall(r'^test (\S+) \.\.\. ok$', log, re.MULTILINE))
    if len(tests) != 14:
        raise SystemExit('Expected actual14 test names')
    binding = {
        'head': (root / 'originals/B/head.txt').read_text().strip(),
        'source_approval': 'source-approved by parent; diagnostic sources remain unstaged',
        'local_candidate_bytes_match': True,
        'sources': source_rows,
        'artifacts': json.loads((root / 'originals/R/artifact-bindings.json').read_text()),
        'baseline_scope': 'Same snapshot except two restored baseline sources and three diagnostic modules absent; exact delta retained.',
        'snapshot_inventory_scope': 'R and B top-level originals, R bytecode exclusions, five candidate and two baseline sources, bundle artifacts and tool wrapper. Nested source/build trees intentionally not traversed; source.tar and manifests bind them.',
        'linux_tests_passed': tests,
        'known_failures': {name: int((root / 'originals/B' / (name + '.exit')).read_text()) for name in ['all-target-check', 'baseline-all-target-check', 'strict-clippy', 'baseline-strict-clippy']},
        'review': 'pending; GPU source and recurrent statistics not independently approved',
    }
    (root / 'source-binding.json').write_text(json.dumps(binding, indent=2) + '\n')
    for name in ['originals.tsv', 'diagnostic-only.patch', 'source-binding.json']:
        (root / name).chmod(0o444)
    manifest = []
    for path in sorted(root.rglob('*')):
        if path.is_file() and path.name != 'package.tsv':
            data = path.read_bytes()
            manifest.append('\t'.join([
                hashlib.sha256(data).hexdigest(), str(len(data)),
                str(int(path.stat().st_mode & 0o222 == 0)), path.relative_to(root).as_posix(),
            ]))
    with (root / 'package.tsv').open('x') as stream:
        stream.write('\n'.join(manifest) + '\n')
    (root / 'package.tsv').chmod(0o444)


if __name__ == '__main__':
    main()
