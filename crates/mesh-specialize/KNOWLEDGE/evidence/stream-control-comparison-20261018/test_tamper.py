# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 -B -m unittest -v test_tamper; mutates temporary copies only.
from __future__ import annotations

import gzip
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Callable

from archive_io import JSON, OMITTED_SHA, Refused, digest, mapping, parse, sequence, text
from facts import comparison, lifecycle, recovery
from verify import load, verify

ROOT = Path(__file__).resolve().parent


def reseal(root: Path) -> None:
    files = {str(path.relative_to(root)): {'sha256': digest(path.read_bytes()), 'bytes': path.stat().st_size}
             for path in sorted(root.rglob('*')) if path.is_file() and path.name != 'seal.json'}
    (root / 'seal.json').write_text(json.dumps({'schema': 1, 'files': files,
        'total_payload_bytes': sum(row['bytes'] for row in files.values())}, indent=2, sort_keys=True) + '\n')


class Tamper(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'archive'
        shutil.copytree(ROOT, self.root)
        for path in self.root.rglob('*'):
            path.chmod(0o755 if path.is_dir() else 0o644)
        self.root.chmod(0o755)
        self.archive = load(self.root)

    def change(self, namespace: str, name: str, edit: Callable[[dict[str, JSON]], None]) -> None:
        row = next(row for row in self.archive.rows(namespace) if text(row['path']).endswith('/' + name))
        path = self.root / text(row['retained'])
        document = mapping(parse(gzip.decompress(path.read_bytes())))
        edit(document)
        path.write_bytes(gzip.compress((json.dumps(document) + '\n').encode(), mtime=0))

    def test_accepts_sealed_current_tree_with_explicit_omission(self) -> None:
        verify(self.root)

    def test_refuses_omitted_payload_access_in_both_namespaces(self) -> None:
        for namespace in ('local', 'original'):
            with self.subTest(namespace=namespace):
                name = 'remote-tree/services.journal.jsonl' if namespace == 'local' else 'services.journal.jsonl'
                with self.assertRaisesRegex(Refused, 'payload unavailable'):
                    self.archive.raw(namespace, name)

    def test_rejects_wrong_omission_bindings_after_reseal(self) -> None:
        path = self.root / 'omissions.json'
        original = path.read_bytes()
        for field, value in (('namespace', 'recovery'), ('path', '/wrong/services.journal.jsonl'),
                             ('sha256', '0' * 64), ('bytes', 7338), ('retained', 'blobs/wrong.gz')):
            with self.subTest(field=field):
                doc = mapping(parse(original))
                mapping(sequence(doc['artifacts'])[0])[field] = value
                path.write_text(json.dumps(doc))
                reseal(self.root)
                with self.assertRaisesRegex(Refused, 'privacy omission binding'):
                    verify(self.root)

    def test_rejects_arbitrary_omission_after_reseal(self) -> None:
        path = self.root / 'omissions.json'
        doc = mapping(parse(path.read_bytes()))
        sequence(doc['artifacts']).append(self.archive.rows('recovery')[0])
        path.write_text(json.dumps(doc))
        reseal(self.root)
        with self.assertRaisesRegex(Refused, 'privacy omission binding'):
            verify(self.root)

    def test_rejects_missing_omission_after_reseal(self) -> None:
        (self.root / 'omissions.json').unlink()
        reseal(self.root)
        with self.assertRaises(FileNotFoundError):
            verify(self.root)

    def test_rejects_reintroduced_excluded_blob_after_reseal(self) -> None:
        (self.root / 'blobs' / (OMITTED_SHA + '.gz')).write_bytes(gzip.compress(b'synthetic journal', mtime=0))
        reseal(self.root)
        with self.assertRaisesRegex(Refused, 'excluded payload reintroduced'):
            verify(self.root)

    def test_rejects_missing_nonexcluded_payload_after_reseal(self) -> None:
        (self.root / text(self.archive.rows('recovery')[0]['retained'])).unlink()
        reseal(self.root)
        with self.assertRaises(FileNotFoundError):
            verify(self.root)

    def test_rejects_wrong_historical_omitted_receipt_metadata(self) -> None:
        for field, value in (('sha256', '0' * 64), ('bytes', 7338)):
            with self.subTest(field=field):
                row = self.archive.row('local', 'LOCAL-FINAL-SEAL.json')
                path = self.root / text(row['retained'])
                original = (ROOT / text(row['retained'])).read_bytes()
                path.write_bytes(original)
                self.change('local', 'LOCAL-FINAL-SEAL.json', lambda doc: mapping(
                    mapping(doc['files'])['remote-tree/services.journal.jsonl']).update({field: value}))
                with self.assertRaisesRegex(Refused, 'historical seal metadata'):
                    lifecycle(self.archive)

    def test_rejects_coordinated_lifecycle_success_even_with_resealed_members(self) -> None:
        self.change('original', 'final.json', lambda doc: doc.update(exit_code=0, restored=True, recovery_needed=False))
        self.change('original', 'external-recovery.json', lambda doc: mapping(doc['final']).update(
            exit_code=0, restored=True, recovery_needed=False))
        self.change('local', 'execution-summary.json', lambda doc: doc.update(overall='PASSED', restored=True))
        reseal(self.root)
        with self.assertRaisesRegex(Refused, 'original failure erased'):
            lifecycle(self.archive)
        with self.assertRaises(Refused):
            verify(self.root)

    def test_rejects_workload_report_mismatch_semantically(self) -> None:
        self.change('original', 'report.json', lambda doc: doc.update(prompt_tokens=512))
        with self.assertRaisesRegex(Refused, 'workload/report mismatch'):
            comparison(self.archive)

    def test_rejects_erasure_of_failure(self) -> None:
        self.change('original', 'final.json', lambda doc: doc.update(errors=[]))
        with self.assertRaisesRegex(Refused, 'original failure erased'):
            lifecycle(self.archive)

    def test_rejects_loss_of_recovery_limits(self) -> None:
        self.change('recovery', 'recovery-complete.json', lambda doc: doc.update(original_natural_wait_claimed=True))
        with self.assertRaisesRegex(Refused, 'bounded recovery facts'):
            recovery(self.archive)

    def test_rejects_recovery_scan_order_mismatch(self) -> None:
        self.change('recovery', 'absence-2.json', lambda doc: doc.update(started_monotonic=1))
        with self.assertRaisesRegex(Refused, 'recovery scan order'):
            recovery(self.archive)

    def test_rejects_missing_state_region_semantically(self) -> None:
        def erase(doc: dict[str, JSON]) -> None:
            step = mapping(sequence(doc['steps'])[0])
            mapping(mapping(step['state'])['legacy_sha256']).pop('layers.00.gdn.history')
        self.change('original', 'report.json', erase)
        with self.assertRaisesRegex(Refused, '128 regions required'):
            comparison(self.archive)

    def test_rejects_lost_claim_limits_after_reseal(self) -> None:
        path = self.root / 'claims.json'
        doc = mapping(parse(path.read_bytes()))
        doc['not_attested'] = []
        path.write_text(json.dumps(doc))
        reseal(self.root)
        with self.assertRaisesRegex(Refused, 'claims scope changed'):
            verify(self.root)

    def test_rejects_mutated_artifact(self) -> None:
        (self.root / 'README.md').write_text('mutation')
        with self.assertRaises(Refused):
            verify(self.root)

    def test_rejects_missing_artifact(self) -> None:
        (self.root / 'README.md').unlink()
        with self.assertRaises(Refused):
            verify(self.root)

    def test_rejects_extra_artifact(self) -> None:
        (self.root / 'extra').write_text('extra')
        with self.assertRaises(Refused):
            verify(self.root)

    def test_rejects_symlink(self) -> None:
        (self.root / 'README.md').unlink()
        (self.root / 'README.md').symlink_to(ROOT / 'README.md')
        with self.assertRaisesRegex(Refused, 'symlink'):
            verify(self.root)

    def test_rejects_unsafe_seal_path(self) -> None:
        path = self.root / 'seal.json'
        doc = mapping(parse(path.read_bytes()))
        mapping(doc['files'])['../escape'] = {'sha256': '0' * 64, 'bytes': 0}
        path.write_text(json.dumps(doc))
        with self.assertRaisesRegex(Refused, 'unsafe member path'):
            verify(self.root)

    def test_rejects_rewritten_inventory_even_after_reseal(self) -> None:
        path = self.root / 'inventory.json'
        rows = sequence(parse(path.read_bytes()))
        mapping(rows[0])['retained'] = '../escape'
        path.write_text(json.dumps(rows))
        reseal(self.root)
        with self.assertRaisesRegex(Refused, 'immutable inventory changed'):
            verify(self.root)

    def test_rejects_duplicate_json_key(self) -> None:
        with self.assertRaisesRegex(Refused, 'duplicate JSON key'):
            parse(b'{"review":"PENDING","review":"APPROVED"}')


if __name__ == '__main__':
    unittest.main()
