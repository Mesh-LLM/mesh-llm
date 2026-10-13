from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import stats


class SampleCapacityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.report = self.root / "report.json"
        self.output = self.root / "samples.jsonl"
        self.report.write_text(json.dumps({
            "completed": True,
            "status": "completed",
            "model_source": {"source_sha256": stats.EXPECTED_MODEL_SHA},
            "prompt_tokens": 3,
            "configured_capacity": 9,
            "execution": {"stream_forward": {"kv_dtype": "bf16"}},
            "repetitions": [{"generated_token_ids": list(range(256))}],
        }), encoding="utf-8")

    def run_sample(self, expected_capacity: int | None) -> dict:
        command = [
            sys.executable, str(Path(stats.__file__)), "sample-ours",
            "--kv", "bf16", "--mode", "off", "--order", "AB", "--out", str(self.output),
            "--rep", "1", "--position", "1", "--report", str(self.report),
            "--cell", "fixture,in=3", "--input-tokens", "3", "--kind", "model",
            "--expect-kv", "bf16",
        ]
        if expected_capacity is not None:
            command.extend(["--expect-capacity", str(expected_capacity)])
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        return json.loads(self.output.read_text(encoding="utf-8").splitlines()[-1])

    def test_records_valid_when_requested_capacity_matches(self) -> None:
        sample = self.run_sample(9)
        self.assertTrue(sample["valid"])
        self.assertEqual(sample["reasons"], [])

    def test_records_invalid_when_requested_capacity_differs(self) -> None:
        sample = self.run_sample(10)
        self.assertFalse(sample["valid"])
        self.assertEqual(sample["reasons"], ["configured_capacity 9 != 10"])

    def test_records_invalid_when_capacity_is_missing(self) -> None:
        report = json.loads(self.report.read_text(encoding="utf-8"))
        del report["configured_capacity"]
        self.report.write_text(json.dumps(report), encoding="utf-8")
        sample = self.run_sample(9)
        self.assertFalse(sample["valid"])
        self.assertEqual(sample["reasons"], ["configured_capacity None is not an integer"])

    def test_records_invalid_when_capacity_is_bool(self) -> None:
        self.assert_invalid_capacity(True)

    def test_records_invalid_when_capacity_is_float(self) -> None:
        self.assert_invalid_capacity(9.0)

    def test_records_invalid_when_capacity_is_string(self) -> None:
        self.assert_invalid_capacity("9")

    def test_omission_preserves_existing_behavior(self) -> None:
        report = json.loads(self.report.read_text(encoding="utf-8"))
        report["configured_capacity"] = "unexpected but historically unchecked"
        self.report.write_text(json.dumps(report), encoding="utf-8")
        sample = self.run_sample(None)
        self.assertTrue(sample["valid"])
        self.assertEqual(sample["reasons"], [])

    def assert_invalid_capacity(self, capacity: bool | float | str) -> None:
        report = json.loads(self.report.read_text(encoding="utf-8"))
        report["configured_capacity"] = capacity
        self.report.write_text(json.dumps(report), encoding="utf-8")
        sample = self.run_sample(9)
        self.assertFalse(sample["valid"])
        self.assertEqual(sample["reasons"], [f"configured_capacity {capacity!r} is not an integer"])


if __name__ == "__main__":
    unittest.main()
