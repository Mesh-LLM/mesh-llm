#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3.12 -B verify.py [PACKAGE_DIRECTORY]
"""Verify package integrity only, never inference correctness or review approval."""
from __future__ import annotations

import gzip
import hashlib
from pathlib import Path
import re
import stat
import sys
from typing import Final

LIMIT: Final = 1_500_000


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit('FAIL: ' + message)


def member(root: Path, relative: str) -> Path:
    path = Path(relative)
    require(not path.is_absolute() and '..' not in path.parts, 'unsafe path')
    require(path.as_posix() == relative and relative != '.', 'noncanonical path')
    result = root / path
    within = [parent for parent in [result, *result.parents] if parent == root or root in parent.parents]
    require(all(not parent.is_symlink() for parent in within), 'symlink')
    require(result.is_file(), 'missing regular file: ' + relative)
    return result


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) == 2 else __file__).absolute()
    require(len(sys.argv) <= 2, 'usage: verify.py [PACKAGE_DIRECTORY]')
    if len(sys.argv) == 1:
        root = root.parent
    require(root.is_dir() and not root.is_symlink(), 'package directory')
    expected = {'package.tsv'}
    manifest = member(root, 'package.tsv')
    require(manifest.stat().st_mode & 0o222 == 0, 'manifest must be read-only')
    for line in manifest.read_text().splitlines():
        digest, extent, sealed, relative = line.split('\t')
        require(relative not in expected, 'duplicate manifest path')
        require(re.fullmatch('[0-9a-f]{64}', digest) is not None, 'digest format')
        require(extent.isdecimal() and sealed in {'0', '1'}, 'manifest fields')
        expected.add(relative)
        path = member(root, relative)
        require(path.stat().st_size == int(extent), 'size: ' + relative)
        with path.open('rb') as stream:
            require(hashlib.file_digest(stream, 'sha256').hexdigest() == digest, 'hash: ' + relative)
        if sealed == '1':
            require(path.stat().st_mode & 0o222 == 0, 'writable original: ' + relative)
    actual = set()
    total = 0
    for path in root.rglob('*'):
        require(not path.is_symlink(), 'symlink member')
        if path.is_dir():
            require(any(name.startswith(path.relative_to(root).as_posix() + '/') for name in expected), 'extra directory')
            continue
        require(stat.S_ISREG(path.stat().st_mode), 'nonregular member')
        actual.add(path.relative_to(root).as_posix())
        total += path.stat().st_size
    require(actual == expected, 'membership mismatch: ' + str(actual ^ expected))
    require(total <= LIMIT, f'logical bytes {total} exceed {LIMIT}')
    seen = set()
    retained = set()
    for line in member(root, 'originals.tsv').read_text().splitlines():
        digest, extent, packaged, reason, original = line.split('\t')
        require(original not in seen and original.startswith('/'), 'original identity')
        seen.add(original)
        require(re.fullmatch('[0-9a-f]{64}', digest) is not None and extent.isdecimal(), 'original fields')
        if packaged == '-':
            require(bool(reason), 'missing omission reason')
            continue
        require(not reason and packaged in expected, 'retained mapping')
        require(packaged not in retained, 'duplicate retained path')
        retained.add(packaged)
        path = member(root, packaged)
        opener = gzip.open if packaged.endswith('.gz') else open
        count = 0
        checksum = hashlib.sha256()
        with opener(path, 'rb') as stream:
            while chunk := stream.read(65536):
                count += len(chunk)
                require(count <= int(extent), 'decompression extent')
                checksum.update(chunk)
        require(count == int(extent) and checksum.hexdigest() == digest, 'original bytes: ' + original)
    require(retained == {name for name in expected if name.startswith('originals/')}, 'original coverage')
    require(len(member(root, 'README.md').read_text().splitlines()) <= 40, 'README line budget')
    print(f'PASS integrity only: {len(actual)} files, {total} logical bytes; '
          f'{len(retained)} retained / {len(seen)} inventoried originals. No correctness or approval claim.')


if __name__ == '__main__':
    main()
