#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3.12 -B test_verify.py. Removes only owned temporary copies.
from __future__ import annotations

import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main() -> None:
    root = Path(__file__).resolve().parent
    for fault in ['hash', 'membership', 'read_only', 'symlink', 'decompressed_hash', 'budget']:
        with tempfile.TemporaryDirectory(prefix='.tamper-', dir=root) as temporary:
            copy = Path(temporary) / 'package'
            shutil.copytree(root, copy, ignore=shutil.ignore_patterns('.tamper-*'))
            target = copy / 'originals/R/workload-exit.json'
            match fault:
                case 'hash':
                    target.chmod(0o644)
                    data = target.read_bytes()
                    target.write_bytes(b'X' + data[1:])
                    target.chmod(0o444)
                case 'membership':
                    (copy / 'unexpected').write_bytes(b'extra')
                case 'read_only':
                    target.chmod(0o644)
                case 'symlink':
                    (copy / 'unexpected').symlink_to(target)
                case 'decompressed_hash' | 'budget':
                    relative = 'originals.tsv' if fault == 'decompressed_hash' else 'review.json'
                    changed = copy / relative
                    changed.chmod(0o644)
                    if fault == 'decompressed_hash':
                        rows = changed.read_text().splitlines()
                        index = next(index for index, row in enumerate(rows) if 'depth1-off.json.gz' in row)
                        fields = rows[index].split('\t')
                        fields[0] = '0' * 64
                        rows[index] = '\t'.join(fields)
                        changed.write_text('\n'.join(rows) + '\n')
                        changed.chmod(0o444)
                    else:
                        changed.write_bytes(b' ' * 1_500_001)
                        changed.chmod(0o444)
                    manifest = copy / 'package.tsv'
                    manifest.chmod(0o644)
                    lines = manifest.read_text().splitlines()
                    for index, line in enumerate(lines):
                        fields = line.split('\t')
                        if fields[3] == relative:
                            fields[0] = hashlib.sha256(changed.read_bytes()).hexdigest()
                            fields[1] = str(changed.stat().st_size)
                            lines[index] = '\t'.join(fields)
                    manifest.write_text('\n'.join(lines) + '\n')
                    manifest.chmod(0o444)
                case _:
                    raise SystemExit('unknown test fault')
            result = subprocess.run(
                [sys.executable, '-B', str(root / 'verify.py'), str(copy)],
                text=True, capture_output=True, check=False,
            )
            if result.returncode == 0 or 'FAIL:' not in result.stderr:
                raise SystemExit(f'Tamper accepted or unexpected failure: {fault}: {result}')
            print(f'{fault}: rejected: {result.stderr.strip()}')
    print('PASS: six temporary-copy tamper cases rejected; owned temporary copies removed')


if __name__ == '__main__':
    main()
