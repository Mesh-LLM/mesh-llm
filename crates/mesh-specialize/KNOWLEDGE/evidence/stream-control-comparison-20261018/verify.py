# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 -B verify.py [archive-directory]; stdlib, offline, read-only.
from __future__ import annotations

import ast
import gzip
import sys
from pathlib import Path
from typing import Final

from archive_io import OMITTED_SHA, Archive, Refused, digest, mapping, parse, require, safe, sequence, sha, text
from facts import comparison, lifecycle, recovery, source_bindings

INVENTORY_SHA: Final = 'cff3f0bfbd2d7c1d33c8eab471998058d5304b593abafbfd7530d0ad2f7483a6'


def load(root: Path) -> Archive:
    inventory = root / 'inventory.json'
    require(digest(inventory.read_bytes()) == INVENTORY_SHA, 'immutable inventory changed')
    rows = tuple(mapping(row) for row in sequence(parse(inventory.read_bytes())))
    require(len(rows) == 140, 'inventory count')
    omitted = [row for row in rows if row['sha256'] == OMITTED_SHA]
    require(len(omitted) == 2 and {text(row['namespace']) for row in omitted} == {'local', 'original'},
            'privacy omission inventory binding')
    expected_omissions = {'schema': 1, 'reason': 'credential-bearing journal; current-tree privacy omission',
                         'artifacts': [{key: row[key] for key in ('namespace', 'path', 'sha256', 'bytes', 'retained')}
                                       for row in omitted]}
    require(parse((root / 'omissions.json').read_bytes()) == expected_omissions, 'privacy omission binding')
    identities: set[tuple[str, str]] = set()
    for row in rows:
        namespace, path = text(row['namespace']), text(row['path'])
        require((namespace, path) not in identities, 'duplicate inventory artifact')
        identities.add((namespace, path))
        require(Path(path).is_absolute() and '..' not in Path(path).parts, 'unsafe original path')
        checksum = sha(row['sha256'])
        require(row['before_sha256'] == row['after_sha256'] == checksum, 'changed original')
        name = safe(row['retained'])
        require(name == 'blobs/' + checksum + '.gz' and row['encoding'] == 'gzip', 'blob binding')
        if checksum == OMITTED_SHA:
            require(not (root / name).exists(), 'excluded payload reintroduced')
            continue
        with gzip.open(root / name, 'rb') as stream:
            data = stream.read(4_000_001)
        require(len(data) <= 4_000_000 and len(data) == row['bytes'] and digest(data) == checksum,
                'decompressed original hash/size')
    archive = Archive(root, rows)
    require({name: len(archive.rows(name)) for name in ('local', 'original', 'recovery', 'source')}
            == {'local': 78, 'original': 40, 'recovery': 20, 'source': 2}, 'namespace counts')
    return archive


def members(root: Path) -> None:
    require(not root.is_symlink(), 'symlink root')
    seal = mapping(parse((root / 'seal.json').read_bytes()))
    require(set(seal) == {'schema', 'files', 'total_payload_bytes'} and seal['schema'] == 1, 'seal schema')
    files = mapping(seal['files'])
    expected = {safe(name) for name in files} | {'seal.json'}
    expected_dirs = {str(parent) for name in expected for parent in Path(name).parents if str(parent) != '.'}
    actual: set[str] = set()
    total = 0
    directories: set[str] = set()
    for path in root.rglob('*'):
        name = str(path.relative_to(root))
        require(not path.is_symlink(), 'symlink member')
        if path.is_dir():
            directories.add(name)
            continue
        require(path.is_file() and path.stat().st_nlink == 1, 'nonregular or hardlinked member')
        actual.add(name)
        data = path.read_bytes()
        total += len(data)
        if name != 'seal.json':
            require(name in files, 'extra member')
            receipt = mapping(files[name])
            require(set(receipt) == {'sha256', 'bytes'} and sha(receipt['sha256']) == digest(data)
                    and receipt['bytes'] == len(data), 'sealed artifact mutation')
    require(actual == expected and directories == expected_dirs, 'missing/extra membership')
    require(total <= 2_000_000 and total - (root / 'seal.json').stat().st_size == seal['total_payload_bytes'],
            'archive size mismatch')


def claims(root: Path) -> None:
    expected = {'review': 'APPROVED_ARCHIVE_ONLY', 'comparison': 'PASSED_BOUNDED_SHARED_WEIGHT_KERNEL',
                'original_lifecycle': 'FAILED', 'recovery': 'SUCCESSFUL_BOUNDED_CURRENT_OBSERVATION',
                'original_exit': 1, 'original_restored': False, 'original_recovery_needed': True,
                'original_stop_wait_absence_proven': False, 'recovery_waitpid_reaping_proven': False,
                'historical_M5_cleanup_blocker': 'REMAINS',
                'not_attested': ['independent_mathematics', 'full_control', 'full512', 'M5', 'native',
                                 'quality', 'performance', 'build'],
                'collection_actions': 'READ_ONLY_SSH_AND_LOCAL_READS_ONLY'}
    require(parse((root / 'claims.json').read_bytes()) == expected, 'claims scope changed')
    require(len((root / 'README.md').read_text().splitlines()) <= 40, 'README too long')


def syntax(archive: Archive) -> None:
    count = 0
    for row in archive.inventory:
        path = text(row['path'])
        if path.endswith('.py'):
            data = gzip.decompress((archive.root / safe(row['retained'])).read_bytes())
            compile(data, path, 'exec')
            count += 1
    for path in archive.root.glob('*.py'):
        source = path.read_bytes()
        compile(source, str(path), 'exec')
        tree = ast.parse(source)
        for node in tree.body:
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == 'REMOTE':
                require(isinstance(node.value, ast.Constant) and isinstance(node.value.value, str), 'snippet shape')
                compile(node.value.value, str(path) + ':REMOTE', 'exec')
    require(count >= 20, 'archived Python syntax coverage')


def verify(root: Path) -> None:
    members(root)
    claims(root)
    archive = load(root)
    comparison(archive)
    lifecycle(archive)
    recovery(archive)
    source_bindings(archive)
    syntax(archive)


def main() -> int:
    if sys.argv[1:] == ['--help']:
        print('Usage: python3 -B verify.py [archive-directory] (offline receipt verification only)')
        return 0
    try:
        require(len(sys.argv) <= 2, 'expected zero or one archive path')
        root = Path(sys.argv[1]) if len(sys.argv) == 2 else Path(__file__).resolve().parent
        verify(root)
    except (Refused, OSError, ValueError, KeyError, TypeError, SyntaxError, EOFError) as error:
        print('REFUSED: ' + str(error), file=sys.stderr)
        return 1
    print('VERIFIED: 5 steps / 640 regions; original FAILED; separate bounded recovery; review APPROVED_ARCHIVE_ONLY; '
          '2 journal bindings historical metadata only, payload omitted')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
