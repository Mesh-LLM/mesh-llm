#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# How to run: python3.14 -B verify.py [PACKAGE_DIRECTORY]
from __future__ import annotations

from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
import sys


@dataclass(frozen=True, slots=True)
class EvidenceError(Exception):
    detail: str

    def __str__(self) -> str:
        return self.detail


def require(condition: bool, detail: str) -> None:
    if not condition:
        raise EvidenceError(detail)


def payload(path: Path) -> bytes:
    data = path.read_bytes()
    return gzip.decompress(data) if path.suffix == '.gz' else data


def verify(root: Path) -> None:
    manifest = json.loads((root / 'manifest.json').read_text())
    paths = {str(path.relative_to(root)) for path in root.rglob('*') if path.is_file()}
    require(paths == set(manifest) | {'manifest.json'}, 'unexpected or missing files')
    require(not any(path.is_symlink() for path in root.rglob('*')), 'symlink in package')
    require(sum((root / name).stat().st_size for name in paths) <= 2000000, 'size limit')
    for name, record in manifest.items():
        data = (root / name).read_bytes()
        require(len(data) == record['bytes'], 'size mismatch: ' + name)
        require(hashlib.sha256(data).hexdigest() == record['sha256'], 'hash mismatch: ' + name)
    originals = json.loads(payload(root / 'originals.json.gz'))
    bindings = {entry['original']: entry for entry in originals}
    require(len(bindings) == len(originals), 'duplicate original')
    checked = 0
    for entry in originals:
        require(Path(entry['original']).is_absolute(), 'relative original')
        require(len(entry['sha256']) == 64 and bool(entry['reason']), 'invalid provenance')
        if entry['stored'] is not None:
            data = payload(root / entry['stored'])
            require(len(data) == entry['bytes'], 'original size mismatch: ' + entry['original'])
            require(hashlib.sha256(data).hexdigest() == entry['sha256'], 'original hash mismatch')
            checked += 1
    live = root / 'live'
    seal = json.loads(payload(live / 'offline-final-v2/seal.json.gz'))
    require(len(seal) == 1241, 'live seal count')
    for name, digest in seal.items():
        require(bindings[name]['sha256'] == digest, 'live seal binding: ' + name)
    archive_seal = json.loads(payload(root / 'archive/evidence-sha256.json.gz'))
    require(len(archive_seal) == 932, 'archive seal count')
    for name, digest in archive_seal.items():
        require(bindings['/tmp/native-request-archive-20261017.cE4eTm/' + name]['sha256'] == digest,
                'archive seal binding: ' + name)
    for name in ('original-bindings.json.gz', 'installed-bindings.json.gz'):
        for original, digest in json.loads(payload(live / name)).items():
            require(bindings[original]['sha256'] == digest, 'source binding: ' + original)
    before = payload(root / 'archive/sources-before.json.gz')
    after = bindings['/tmp/native-request-archive-20261017.cE4eTm/sources-after.json']
    require(hashlib.sha256(before).hexdigest() == after['sha256'], 'archive before/after differ')
    counts = json.loads((root / 'counts.json').read_text())
    require(counts['archive_primary_input_files'] == 3391, 'archive primary count')
    source_maps = json.loads(before)
    primary = list(source_maps.values())[:2]
    require(len(set(primary[0]) | set(primary[1])) == 3391, 'archive input union')
    for sources in source_maps.values():
        for original, digest in sources.items():
            require(bindings[original]['sha256'] == digest, 'archive input binding')
    for line in (root / 'build/final-receipts.sha256').read_text().splitlines():
        digest, original = line.split(maxsplit=1)
        original = str(Path('/home/ndizazzo/dev/mesh/worktrees/native-request-20261017.trou4P') / original)
        require(bindings[original]['sha256'] == digest, 'final build receipt binding')
    for name, calls in (('task-exit.json', 2), ('task-exit-final.json', 12)):
        receipt = json.loads((live / name).read_text())
        require(receipt == {'rc': 1, 'measured_calls': calls, 'completed': False}, 'live failure lost')
    final = json.loads((live / 'offline-final-v2/task-exit.json').read_text())
    require(final['rc'] == 0 and final['completed'] is True, 'offline success missing')
    require(final['workload_task_exits_remain_failed'] is True, 'offline/live conflated')
    for key, value in {'measured_calls': 12, 'identity_pairs': 2, 'native_admitted': 10,
                       'controls_native_rejected': 2, 'accepted_output_admitted': 12,
                       'cross_engine_pairs_per_mode': 2, 'cross_engine_qualified': False}.items():
        require(final[key] == value, 'offline count/status: ' + key)
    require(len(json.loads((live / 'calls.json').read_text())) == 12, 'calls count')
    observations = json.loads((live / 'offline-final-v2/observations.json').read_text())
    require(len(observations) == 10, 'observation count')
    for row in observations:
        observation = row['observation']
        require(observation['actual_output_tokens'] == 256, 'output count')
        require(observation['cross_engine_qualified'] is False, 'qualification claim')
        for source in observation['sources']:
            require(bindings[source['path']]['sha256'] == source['sha256'], 'observation binding')
    receipts = list((live / 'checks').glob('*.receipt.json'))
    require(len(receipts) == 24, 'CLI receipt count')
    require(sum(json.loads(p.read_text())['rc'] == 1 for p in receipts) == 2, 'control rejections')
    summary = json.loads((root / 'archive/summary.json').read_text())
    require(summary['ninfer_verified'] == 245 and summary['ours_missing_native_rejections'] == 52,
            'archive admissions')
    require(summary['performance_claim'] is False and summary['cross_engine_qualified'] is False,
            'archive claim')
    for name, expected in (('candidate-test-resident_model_bench::speculation.log', 2),
                           ('candidate-test-committed_output_timing.log', 7),
                           ('candidate-test-speculation::accounting.log', 10),
                           ('candidate-xtask-tests.log', 137)):
        require(f'test result: ok. {expected} passed;' in (root / 'build' / name).read_text(),
                'Linux test proof: ' + name)
    print(f'PASS: {len(paths)} files, {sum((root / n).stat().st_size for n in paths)} bytes; '
          f'{len(originals)} originals, {checked} copied bindings, 1241 live and 932 archive seal bindings; '
          'live rc1/rc1 distinct from offline rc0; 10 observations, 24 CLI receipts')


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) == 2 else Path(__file__).resolve().parent
    try:
        verify(root)
    except (EvidenceError, OSError, ValueError, KeyError, TypeError) as error:
        print(f'FAIL: {error}', file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
