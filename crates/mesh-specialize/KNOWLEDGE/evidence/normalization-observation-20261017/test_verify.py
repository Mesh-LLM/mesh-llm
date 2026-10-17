#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# How to run: python3 -B test_verify.py
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent


def seal(root: Path) -> None:
    rows = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "MANIFEST.tsv":
            raw = path.read_bytes()
            rows.append(f"{hashlib.sha256(raw).hexdigest()}\t{len(raw)}\t{path.relative_to(root)}")
    (root / "MANIFEST.tsv").write_text("\n".join(rows) + "\n")


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.owned = tempfile.TemporaryDirectory(prefix="normalization-package-test-")
        self.addCleanup(self.owned.cleanup)
        self.copy = Path(self.owned.name) / "package"
        shutil.copytree(ROOT, self.copy)

    def run_verifier(self) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-B", str(ROOT / "verify.py"), str(self.copy)],
            capture_output=True, text=True, check=False,
        )

    def test_accepts_when_package_is_unchanged(self) -> None:
        result = self.run_verifier()
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_rejects_when_retained_array_is_mutated(self) -> None:
        with (self.copy / "derived-normalization.json").open("ab") as stream:
            stream.write(b" ")
        result = self.run_verifier()
        self.assertEqual(result.returncode, 1)
        self.assertIn("integrity:", result.stderr)

    def test_rejects_when_original_is_missing(self) -> None:
        (self.copy / "originals/R/prompt.json").unlink()
        result = self.run_verifier()
        self.assertEqual(result.returncode, 1)
        self.assertIn("missing", result.stderr)

    def test_rejects_when_extra_file_is_added(self) -> None:
        (self.copy / "unexpected").write_bytes(b"extra")
        result = self.run_verifier()
        self.assertEqual(result.returncode, 1)
        self.assertIn("extra", result.stderr)

    def test_rejects_when_strict_success_is_resealed(self) -> None:
        path = self.copy / "derived-normalization.json"
        data = json.loads(path.read_text())
        data["all_passed"] = True
        path.write_text(json.dumps(data))
        seal(self.copy)
        result = self.run_verifier()
        self.assertEqual(result.returncode, 1)
        self.assertIn("strict failure relabeled", result.stderr)

    def test_rejects_when_workload_success_is_resealed(self) -> None:
        path = self.copy / "originals/R/final-summary.json"
        data = json.loads(path.read_text())
        data["strict"]["status"] = "PASS"
        path.write_text(json.dumps(data))
        seal(self.copy)
        result = self.run_verifier()
        self.assertEqual(result.returncode, 1)

    def test_rejects_when_resealed_array_disagrees_with_encoding(self) -> None:
        path = self.copy / "derived-normalization.json"
        data = json.loads(path.read_text())
        data["normalization_observation"]["report"]["captures"]["A"]["normalized"]["bf16_bits"][0] ^= 1
        path.write_text(json.dumps(data))
        seal(self.copy)
        result = self.run_verifier()
        self.assertEqual(result.returncode, 1)
        self.assertIn("capture encoding", result.stderr)


if __name__ == "__main__":
    unittest.main()
