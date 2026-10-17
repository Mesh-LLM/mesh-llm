#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3.12 -B collect.py, once in this new directory.
"""Copy frozen evidence only; never execute original writers or workloads."""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Final

REMOTE: Final = r'''
import base64, gzip, hashlib, json
from pathlib import Path
R = Path('/home/ndizazzo/dev/mesh/worktrees/recurrence-operands-observation-20261017.j4VTIB')
B = Path('/home/ndizazzo/dev/mesh/worktrees/recurrence-operands-final-20261017.Rmvpd7')
rows = []
def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()
def record(path, name, reason=''):
    checksum = digest(path)
    row = dict(original=str(path), bytes=path.stat().st_size, sha256=checksum,
               packaged='', omission_reason=reason)
    if not reason:
        data = path.read_bytes()
        if len(data) > 100000:
            data = gzip.compress(data, compresslevel=9, mtime=0)
            name += '.gz'
        row.update(packaged=name, payload=base64.b64encode(data).decode())
    rows.append(row)
for path in sorted(R.rglob('*')):
    if path.is_file():
        reason = 'Large preservation manifest retained remotely; SHA/bytes bound here.' if path.name.startswith('preservation-') and path.suffix == '.json' and path.stat().st_size > 100000 else ''
        record(path, 'originals/R/' + str(path.relative_to(R)), reason)
excluded = {'head.tar', 'source.tar', 'bundle.tar.gz', 'paths.nul', 'source.sha256',
            'source-after.sha256', 'local-source-final.sha256'}
for path in sorted(B.iterdir()):
    if path.is_file():
        record(path, 'originals/B/' + path.name,
               'Large archive or source manifest retained remotely; digest-only binding.' if path.name in excluded else '')
bindings = json.loads((R / 'source-bindings.json').read_text())
for relative, checksum in bindings.items():
    path = B / 'src' / relative
    assert digest(path) == checksum
    record(path, 'originals/candidate/' + relative)
for relative in [
 'crates/mesh-specialize/src/kernels/cuda/stream_forward/verify_check.rs',
 'crates/mesh-specialize/src/kernels/stream_verify_check.rs',
 'crates/mesh-specialize/src/kernels/cuda/stream_forward/verify_check/layer00_comparison.rs',
]:
    path = B / 'baseline' / relative
    record(path, 'originals/baseline/' + relative)
for name in ['bundle/xtask', 'bundle/probes.ptx', 'tooling/rustup']:
    record(B / name, '', 'Executable/PTX/tool wrapper retained remotely; digest-only binding.')
for name in ['check.py', 'depth1-off.invocation.json', 'workload-exit.json']:
    path = R.parent / 'target-recovery-eager-20261017.5WSFKJ' / name
    if path.exists():
        record(path, 'originals/eager/' + name)
for name in ['run.py', 'observe.py', 'frozen-invocation.json']:
    path = R.parent / 'layer00-gdn-observation-20261017.CHtelv' / name
    record(path, 'originals/prior/' + name)
checked = 0
for line in (B / 'source.sha256').read_text().splitlines():
    checksum, relative = line.split('  ', 1)
    assert digest(B / 'src' / relative) == checksum, relative
    checked += 1
assert (B / 'source.sha256').read_bytes() == (B / 'source-after.sha256').read_bytes() == (B / 'local-source-final.sha256').read_bytes()
receipt_mismatches = []
for root, manifest in [(B, 'receipt.sha256'), (B, 'evidence.sha256'), (R, 'receipt.sha256')]:
    for line in (root / manifest).read_text().splitlines():
        checksum, relative = line.split('  ', 1)
        actual = digest(root / relative)
        if actual != checksum:
            receipt_mismatches.append(dict(manifest=str(root / manifest), member=relative, expected=checksum, actual=actual))
assert digest(R / 'depth1-off.json') == 'c0b0070f6d6c17723ece6c2f8324945b9d904bc29e8e080ffa7283a406539908'
print(json.dumps(dict(rows=rows, verification=dict(source_entries_checked=checked,
    source_manifests_identical=True, receipt_manifests_checked=['B/receipt.sha256', 'B/evidence.sha256', 'R/receipt.sha256'],
    selected_sources_match=True, receipt_mismatches=receipt_mismatches)), separators=(',', ':')))
'''


def main() -> None:
    """Write each retained original exclusively into the new package."""
    root = Path(__file__).resolve().parent
    result = subprocess.run(
        ['ssh', 'carrack.patio51.com', 'python3 -'], input=REMOTE,
        text=True, capture_output=True, check=True,
    )
    response = json.loads(result.stdout)
    rows = response['rows']
    for row in rows:
        if row['packaged']:
            data = base64.b64decode(row.pop('payload'), validate=True)
            path = root / row['packaged']
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as stream:
                stream.write(data)
            path.chmod(0o444)
    for name, value in [('inventory.json', rows), ('collection-check.json', response['verification'])]:
        with (root / name).open('x') as stream:
            json.dump(value, stream, indent=2)
            stream.write('\n')
    print(f'Collected {sum(bool(row["packaged"]) for row in rows)} / {len(rows)} originals')


if __name__ == '__main__':
    main()
