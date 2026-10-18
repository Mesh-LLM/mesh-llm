import hashlib
import json
import pathlib

root = pathlib.Path(__file__).parent
original = json.loads((root / "result.json").read_text())
result = json.loads((root / "runner/result.json").read_text())
assert result["comparison_plan"] == original["comparison_plan"]
assert result["comparisons"] == original["comparisons"]
assert result["status"] == "PASS"
assert result["executed_components"] == result["passed_components"] == 20
assert result["raw_arrays_admitted"] == 26
assert result["unexecuted"] == []
assert sum(item["words"] for item in result["comparisons"]) == 6481920
assert result["compared_bytes"] == 25657344
expected = json.loads((root / "runner/expected-manifest.json").read_text())
assert expected == json.loads((root / "expected-manifest.json").read_text())
for item in expected:
    content = (root / "runner" / item["file"]).read_bytes()
    assert hashlib.sha256(content).hexdigest() == item["sha256"]
assert len(json.loads((root / "runner/observed-manifest.json").read_text())) == 26
assert "test result: ok. 21 passed; 0 failed;" in (root / "reference-tests.log").read_text()
(root / "outcome.json").write_text(json.dumps({
    "status": "PASS", "commit": "44812b6570920be5d019f7457e421686bc470c81",
    "actual_host_tests_passed": 21, "actual_host_tests_failed": 0,
    "comparisons_passed": 20, "comparisons_failed": 0, "comparisons_notrun": 0,
    "arrays_admitted": 26, "words": 6481920, "bytes": 25657344,
    "original_plan_and_reports_identical": True, "expected_manifests_identical": True,
    "original_serial_M1_recovery_oracle": "FAIL, unchanged",
    "original_all_passed": False,
    "fp_assumptions": "FP32 correctly rounded FMA, round-to-nearest ties-to-even, gradual underflow. No fast-math or custom target flags. Existing cancellation, subnormal, negative-zero and BF16 RNE tests passed on this host.",
    "scope": "One Linux x86_64 CPU host, retained layer00 two-row fixture only. No GPU/device/inference execution, no model/native recovery/admission/all-layer/general cross-platform qualification.",
    "kb": "none, workspace edits forbidden"
}, indent=2) + "\n")
print("21 tests, 20 exact retained comparisons, 26 arrays; original plan, reports and expected hashes identical")
