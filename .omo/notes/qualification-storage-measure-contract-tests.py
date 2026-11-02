#!/usr/bin/env python3
"""Synthetic contract checks. Run: python3 .omo/notes/qualification-storage-measure-contract-tests.py"""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().with_name("qualification-storage-measure.sh")
PAYLOAD = b"synthetic snapshot bytes"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return json.dumps(value, separators=(",", ":")).encode()


class StorageMeasureContract(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        # On macOS the default temporary path can contain a symlink component.
        self.root = Path(os.path.realpath(self.temporary.name))

    def measure(self, path, expected_exit):
        result = subprocess.run(
            ["bash", str(SCRIPT), str(path)], capture_output=True, text=True, check=False
        )
        self.assertEqual(result.returncode, expected_exit, result.stdout + result.stderr)
        self.assertEqual(result.stderr, "")
        return json.loads(result.stdout)

    def fixture(self, name="batch", hardlink=None, malformed=False):
        batch = self.root / name
        store = batch / "state-bytes"
        store.mkdir(parents=True)
        chunk = store / (digest(PAYLOAD) + "-chunk")
        if hardlink is None:
            chunk.write_bytes(PAYLOAD)
            chunk.chmod(0o444)
        else:
            os.link(hardlink, chunk)
        entries = [{"bytes": 0 if malformed else len(PAYLOAD), "sha256": digest(PAYLOAD)}]
        manifest_data = encoded(entries)
        manifest = store / (digest(manifest_data) + "-manifest.json")
        manifest.write_bytes(manifest_data)
        manifest.chmod(0o444)
        blob = {"path": str(manifest), "bytes": len(PAYLOAD), "sha256": digest(PAYLOAD)}
        state = {"past": 1, "capacity": 4, "poisoned": False,
                 "regions": [{"range": {"name": "test.gdn.history", "offset": 0,
                                         "bytes": len(PAYLOAD)}, "data": blob}]}
        boundary = {"index": 0, "first": 0, "rows": 1, "phase": "target_exported",
                    "target": state, "draft": None, "hidden": blob,
                    "terminal_logits": None, "terminal_token": None,
                    "dispatch": {"body_entries": [], "head_launches": 0,
                                 "selection_launches": 0}}
        trial = {"boundaries": [boundary], "continuation": None, "failure": None,
                 "retained_primed": False, "draft_chunk_rows": 6}
        report = {"schema": "prefill-boundary-v2", "all_passed": True, "error": None,
                  "claim": "phase-b-evidence-only",
                  "request": {"tokens": [7], "chunk_rows": 512, "capacity": 4,
                              "output_tokens": 2, "path": "fresh", "depth": 1,
                              "graph": "off", "kv": "bf16", "stop_tokens": [],
                              "failure": "none"}, "run": trial, "skip": trial}
        (batch / "case-0000.json").write_bytes(encoded(report))
        return chunk, manifest

    def test_valid_snapshots_and_hardlinks(self):
        chunk, first_manifest = self.fixture("a")
        other, second_manifest = self.fixture("b", hardlink=chunk)
        self.assertEqual(chunk.stat().st_ino, other.stat().st_ino)
        result = self.measure(self.root, 0)
        self.assertEqual(result["status"], "measured")
        self.assertEqual(result["warnings"], [])
        snapshots = result["snapshots"]
        self.assertEqual(snapshots["chunk_files"], 1)
        self.assertEqual(snapshots["chunk_distinct_hashes"], 1)
        self.assertEqual(snapshots["chunk_apparent_bytes"], len(PAYLOAD))
        self.assertEqual(snapshots["chunk_allocated_bytes"], chunk.stat().st_blocks * 512)
        self.assertEqual(snapshots["manifest_files"], 2)
        self.assertEqual(snapshots["manifest_bytes"], first_manifest.stat().st_size + second_manifest.stat().st_size)
        self.assertEqual(len(result["cases"]), 2)
        for case in result["cases"]:
            self.assertEqual(case["blob_references"], 4)
            self.assertEqual(case["referenced_logical_bytes"], 4 * len(PAYLOAD))
            self.assertEqual(case["unique_referenced_chunk_files"], 1)
            self.assertEqual(case["unique_referenced_chunk_apparent_bytes"], len(PAYLOAD))
            self.assertEqual(case["unique_referenced_chunk_allocated_bytes"], chunk.stat().st_blocks * 512)
        # Independent metadata sum, including directories and excluding the duplicate inode.
        objects = [self.root] + list(self.root.rglob("*"))
        unique = {(p.lstat().st_dev, p.lstat().st_ino): p.lstat() for p in objects}
        self.assertEqual(result["totals"]["objects"], len(unique))
        self.assertEqual(result["totals"]["apparent_bytes"], sum(s.st_size for s in unique.values()))
        self.assertEqual(result["totals"]["allocated_bytes"], sum(s.st_blocks * 512 for s in unique.values()))

    def test_malformed_manifest(self):
        self.fixture(malformed=True)
        result = self.measure(self.root, 2)
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["cases"], [])
        self.assertTrue(any("invalid chunk descriptor" in w for w in result["warnings"]))

    def test_missing_chunk(self):
        chunk, _ = self.fixture()
        chunk.unlink()
        result = self.measure(self.root, 2)
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["cases"], [])
        self.assertTrue(any("missing chunk or extent mismatch" in w for w in result["warnings"]))

    def test_no_finished_cases(self):
        (self.root / "state-bytes").mkdir()
        result = self.measure(self.root, 2)
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["cases"], [])
        self.assertIn("no finished measurable cases found", result["warnings"])

    def test_symlink_directory_rejected(self):
        self.fixture()
        alias = self.root / "alias"
        alias.symlink_to(self.root / "batch", target_is_directory=True)
        result = self.measure(alias, 2)
        self.assertEqual(result["status"], "incomplete")
        self.assertIn("symlink in evidence path", result["error"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
