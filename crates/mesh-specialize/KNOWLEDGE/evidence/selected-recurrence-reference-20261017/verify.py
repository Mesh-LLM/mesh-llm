#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
# How to run: python3 -B verify.py [package-directory]. No dependencies required.
from __future__ import annotations

import gzip
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Final

RAW_HASH: Final = 'fe173c56746b4246eaf3ce99638eb8a8b46ec3dece90393e99939006f507610e'


def verify(root: Path) -> None:
    """Verify sealed retained evidence, without executing the original runner."""
    manifest_bytes = (root / 'manifest.json').read_bytes()
    assert (root / 'SEAL.sha256').read_text() == hashlib.sha256(manifest_bytes).hexdigest() + '  manifest.json\n', 'seal'
    manifest = json.loads(manifest_bytes)
    members = {entry['path']: entry for entry in manifest}
    assert len(members) == len(manifest), 'duplicate member'
    files = {str(path.relative_to(root)) for path in root.rglob('*') if not path.is_dir()}
    assert files == set(members) | {'manifest.json', 'SEAL.sha256'}, 'exact membership'
    directories = {str(path.relative_to(root)) for path in root.rglob('*') if path.is_dir()}
    expected_dirs = {str(parent) for name in members for parent in Path(name).parents if str(parent) != '.'}
    assert directories == expected_dirs, 'directory membership'
    assert not any(path.is_symlink() for path in root.rglob('*')), 'symlink'
    for name, entry in members.items():
        path = root / name
        assert path.stat().st_size == entry['bytes'], ('length', name)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry['sha256'], ('hash', name)
    assert sum(path.stat().st_size for path in root.rglob('*') if path.is_file()) <= 2_000_000, 'budget'
    original = root / 'originals'
    with gzip.open(root / 'qualification-inventory.json.gz', 'rt') as stream:
        inventory = json.load(stream)
    original_entries = {item['relative']: item for item in inventory if item['type'] == 'file'}
    assert len(original_entries) == sum(item['type'] == 'file' for item in inventory), 'inventory duplicates'
    assert any(name.startswith('target/') for name in original_entries), 'target inventory'
    assert any(name.startswith('target/') and int(item['mode'], 8) & 0o111 for name, item in original_entries.items()), 'executable inventory'
    for path in original.iterdir():
        entry = original_entries[path.name]
        assert path.stat().st_size == entry['bytes'], ('original bytes', path.name)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry['sha256'], ('original identity', path.name)
    exclusions = json.loads((root / 'excluded.json').read_text())
    assert len(exclusions) == 37, 'exclusion count'
    for entry in exclusions:
        assert entry == {**original_entries[entry['relative']], 'reason': entry['reason']}, 'excluded identity'
        assert entry['reason'] and Path(entry['path']).is_absolute(), 'exclusion scope'
    top = {name for name in original_entries if '/' not in name}
    assert top == {path.name for path in original.iterdir()} | {item['relative'] for item in exclusions}, 'Q top-level coverage'
    raw = next(item for item in exclusions if item['relative'] == 'depth1-off.json')
    assert raw['bytes'] == 54_350_651 and raw['sha256'] == RAW_HASH, 'raw report binding'
    for line in (original / 'retained-files.sha256').read_text().splitlines():
        digest, name = line.split('  ', 1)
        assert original_entries[name]['sha256'] == digest, ('original retained binding', name)
    before = (original / 'source-before.sha256').read_bytes()
    assert before == (original / 'source-after.sha256').read_bytes(), 'source changed'
    assert len(before.splitlines()) == 14, 'source count'
    for line in before.decode().splitlines():
        digest, name = line.split('  ', 1)
        assert hashlib.sha256((root / 'sources' / name).read_bytes()).hexdigest() == digest, ('source binding', name)
    review = json.loads((root / 'review.json').read_text())
    assert review['status'] in ('PENDING', 'COMPLETED'), 'review status'
    if review['status'] == 'COMPLETED':
        assert review['completed_review'], 'review receipt required'
    assert hashlib.sha256((root / 'sources' / review['reviewed_reference']).read_bytes()).hexdigest() == review['reviewed_reference_sha256'], 'reviewed source'
    result = json.loads((original / 'result.json').read_text())
    assert result['status'] == 'PASS' and result['input_sha256'] == RAW_HASH
    assert result['executed_components'] == result['passed_components'] == 20
    assert result['raw_arrays_admitted'] == 26 and result['reference_run_calls'] == 1
    assert result['shape'] == {'rows': 2, 'key_heads': 16, 'value_heads': 48, 'width': 128}
    assert result['compared_bytes'] == 25_657_344 and result['unexecuted'] == []
    comparisons = result['comparisons']
    assert len(comparisons) == 20 and len(set(result['comparison_plan'])) == 20
    assert result['comparison_plan'] == [item['name'] for item in comparisons]
    assert sum(item['words'] for item in comparisons) == 6_481_920
    assert sum(item['bytes'] for item in comparisons) == 25_657_344
    observed = json.loads((original / 'observed-manifest.json').read_text())
    expected = json.loads((original / 'expected-manifest.json').read_text())
    assert len(observed) == 26 and len(expected) == 10
    for item in observed + expected:
        assert original_entries[item['file']]['bytes'] == item['bytes']
        assert original_entries[item['file']]['sha256'] == item['sha256']
    observed_by_path = {item['path']: item for item in observed}
    expected_by_name = {item['name']: item for item in expected}
    for item in comparisons:
        left, right = item['name'].split(' vs ')
        target = observed_by_path[right]
        assert item['status'] == 'PASS'
        assert item['expected_sha256'] == item['observed_sha256'] == target['sha256']
        assert item['bytes'] == target['bytes'] and item['words'] == target['words']
        assert math.prod(item['dimensions']) == item['words']
        if not right.startswith('raw_results/O1/output_'):
            assert expected_by_name[left]['sha256'] == item['expected_sha256']
    assert (original / 'exit-codes.txt').read_text().splitlines() == ['build_exit=101', 'build_final_exit=0', 'negative_exit=0', 'qualification_exit=0']
    assert 'error' in (original / 'build.log').read_text()
    negatives = json.loads((original / 'negative-checks.json').read_text())
    assert negatives[0] == {'accepted': True, 'name': 'valid_raw'}
    assert [item['name'] for item in negatives[1:5]] == ['count', 'hash', 'parser', 'nonfinite']
    assert all(item['rejected'] is True for item in negatives[1:5])
    mismatch = negatives[5]
    assert mismatch['status'] == 'FAIL'
    assert mismatch['first_mismatch']['byte_offset'] == 29
    assert mismatch['first_mismatch']['word_offset'] == 7
    assert mismatch['first_mismatch']['coordinates'] == [0, 0, 7]
    assert len(mismatch['first_mismatch']['neighbors']) == 5
    assert hashlib.sha256((original / 'negative-mismatch-observed.bin').read_bytes()).hexdigest() == mismatch['observed_sha256']
    report = json.loads(gzip.decompress((root / 'report-metadata.json.gz').read_bytes()))
    assert report['all_passed'] is False and report['verify_rows'] == 2
    assert report['native_mtp_admitted'] is False
    assert any(case['passed'] is False for case in report['cases']), 'original failure erased'
    recurrence = report['layer00_diagnostic']['report']['recurrence_operands']['report']
    assert len(recurrence['endpoints']) == 4
    assert all(item['equal'] is True for item in recurrence['endpoints'])
    control = recurrence['same_operand_control']
    assert control['status'] == 'PASS' and control['failures'] == []
    for item in observed:
        node = control
        for component in item['path'].split('/'):
            node = node[int(component)] if isinstance(node, list) else node[component]
        assert node == {'bytes': item['bytes'], 'sha256': item['sha256'],
                        'excluded_little_endian_hex': original_entries[item['file']]['path']}
    print(f'PASS: {len(files)} files; retained evidence integrity only; excluded arithmetic NOT reexecuted; review={review["status"]}')


if __name__ == '__main__':
    verify(Path(sys.argv[1]).resolve() if len(sys.argv) == 2 else Path(__file__).resolve().parent)
