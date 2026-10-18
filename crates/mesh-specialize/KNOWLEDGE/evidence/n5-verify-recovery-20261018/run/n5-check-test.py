# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 -B n5-check-test.py. Synthetic CPU checker-contract fixtures only.
from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("checker", Path(__file__).with_name("n5-observation-check.py"))
assert spec and spec.loader
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)


def fixture():
    comparisons = []
    def add(name: str, size: int = 4) -> None:
        comparisons.append({"name": name, "expected": "a" * 64, "actual": "a" * 64, "bytes": size, "passed": True, "first_byte": None})
    for label, repetitions in [("U/base", 1), ("R/base", 1), ("U/R", 1), ("C/base", 1), ("U/C", 1), ("regenerated/base", 4), ("regenerated endpoint", 4)]:
        for _ in range(repetitions):
            for index in range(128):
                add(f"{label}/layers.{index}")
    for name in ["U/R/whole_initialized_hidden", "U/C/whole_initialized_hidden", "R/C/exports", "R/C/defined_record_hashes"]:
        add(name)
    for _ in range(4):
        for name in ["regenerated hidden", "regenerated exports", "regenerated defined_record_hashes"]:
            add(name)
    for _ in range(6):
        add("fold rejection immutable state")
    for ordinal in range(48):
        physical = ordinal + ordinal // 3
        for suffix in ["independent_base_S0", "independent_base_H0", "record0", "record1", "record2", "record3", "record_projected_rows", "independent_delta", "prefix0", "history_prefix0", "readout_fp32", "readout_bf16", "full_final_state", "full_final_history"]:
            add(f"layer{physical}/{suffix}")
    for prefix in range(1, 6):
        for suffix in ["hidden isolation", "defined_record_hashes"]:
            add(f"fold{prefix}/{suffix}")
        for physical in range(3, 64, 4):
            for component in ["k", "v"]:
                for suffix in (["base", "committed", "uncommitted"] if prefix < 5 else ["base", "committed"]):
                    add(f"prefix{prefix}/layers.{physical:02}.attention.{component}/{suffix}")
        for ordinal in range(48):
            physical = ordinal + ordinal // 3
            add(f"prefix{prefix}/layer{physical}/state", 3145728)
            add(f"prefix{prefix}/layer{physical}/history", 61440)
    gate = {"status": "PASS", "cause": None, "first_failure": None, "retention_error": None, "state_history_comparisons": {"required": 480, "attempted": 480, "pass": 480, "fail": 0, "NOTRUN": 0}, "comparisons": comparisons, "captured_layers": [{"ordinal": ordinal, "physical_layer": ordinal + ordinal // 3, "fields": [{"name": name, "bytes": size, "sha256": "b" * 64} for name, size in zip(checker.NAMES, checker.SIZES)]} for ordinal in range(48)], "resources": {"physical_rows": 5, "capture_bytes": 180000000, "host_layer_working_payload_limit_bytes": 64 * 1024**2, "endpoint_working_payload_estimate_bytes": 39966208, "first_failure_raw_limit_bytes": 32 * 1024**2, "extra_sessions_peak": 2, "measured_peak": False}}
    for key in ["passing_arrays_retained", "independently_replayable_all_layers", "native_mtp_admitted", "model_quality_qualified", "safety_qualified", "performance_claim"]:
        gate[key] = False
    return {"same_verify_recovery": gate, "depth": 4, "verify_rows": 5, "prompt_token_ids": [1] * 106, "pending_token": 760, "reference_greedy": [9662], "cases": [{"accepted": 0, "verify_input": [760, 9663, 9663, 9663, 9663]}]}


class ContractTests(unittest.TestCase):
    def test_complete_synthetic_contract(self) -> None:
        report = fixture()
        self.assertEqual(checker.audit(report, [1] * 106), [])

    def test_incomplete_pass(self) -> None:
        report = fixture()
        report["same_verify_recovery"]["comparisons"].pop()
        self.assertTrue(checker.audit(report, [1] * 106))

    def test_mapping_and_neutrality_rejections(self) -> None:
        for field in ["captured_layers", "comparisons", "resources"]:
            report = fixture()
            gate = report["same_verify_recovery"]
            match field:
                case "captured_layers":
                    gate[field][0]["fields"][-1]["bytes"] = 40960
                case "comparisons":
                    gate[field][0]["actual"] = "c" * 64
                case "resources":
                    gate[field]["extra_sessions_peak"] = 3
            self.assertTrue(checker.audit(report, [1] * 106), field)

    def test_zero_count_failure_is_not_pass(self) -> None:
        report = fixture()
        gate = report["same_verify_recovery"]
        gate.update(status="FAIL", cause="fixture endpoint mismatch", comparisons=[], captured_layers=[], state_history_comparisons={"required": 480, "attempted": 0, "pass": 0, "fail": 0, "NOTRUN": 480})
        self.assertEqual(checker.audit(report, [1] * 106), [])

    def test_continued_after_mismatch(self) -> None:
        report = fixture()
        gate = report["same_verify_recovery"]
        gate["comparisons"][0].update(actual="b" * 64, passed=False, first_byte=0)
        self.assertIn("stop after first mismatch", checker.audit(report, [1] * 106))


if __name__ == "__main__":
    unittest.main()
