#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# How to run: python3.14 -B test_verify.py
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


class VerifyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(__file__).resolve().parent
        self.temporary = tempfile.TemporaryDirectory(dir=self.root, prefix='.verify-test-')
        self.addCleanup(self.temporary.cleanup)
        self.copy = Path(self.temporary.name) / 'package'
        shutil.copytree(self.root, self.copy, ignore=shutil.ignore_patterns('.verify-test-*'))

    def invoke(self) -> subprocess.CompletedProcess[str]:
        return subprocess.run([sys.executable, '-B', str(self.root / 'verify.py'), str(self.copy)],
                              capture_output=True, text=True, check=False)

    def test_rejects_tampered_receipt(self) -> None:
        target = self.copy / 'live/task-exit.json'
        target.write_text('{"rc":0}')
        result = self.invoke()
        self.assertEqual(result.returncode, 1)
        self.assertIn('mismatch', result.stderr)

    def test_rejects_unexpected_file(self) -> None:
        (self.copy / 'extra').write_bytes(b'unexpected')
        result = self.invoke()
        self.assertEqual(result.returncode, 1)
        self.assertIn('unexpected', result.stderr)

    def test_rejects_live_success_even_with_rehashed_manifest(self) -> None:
        target = self.copy / 'live/task-exit.json'
        target.write_text('{"rc":0,"measured_calls":2,"completed":true}')
        manifest_path = self.copy / 'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        manifest['live/task-exit.json'] = {
            'sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
            'bytes': target.stat().st_size,
        }
        manifest_path.write_text(json.dumps(manifest))
        result = self.invoke()
        self.assertEqual(result.returncode, 1)
        self.assertIn('original', result.stderr)


if __name__ == '__main__':
    unittest.main()
