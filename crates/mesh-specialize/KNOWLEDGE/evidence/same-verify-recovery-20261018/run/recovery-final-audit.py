#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 -B recovery-final-audit.py ROOT. Read-only CPU audit.
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys


def main() -> None:
    root = Path(sys.argv[1])
    report = json.loads((root / "depth1-off.json").read_bytes())
    gate = report["same_verify_recovery"]
    items = gate["comparisons"]
    names = [item["name"] for item in items]
    assert gate["status"] == "PASS" and gate["cause"] is None
    assert gate["first_failure"] is None and gate["retention_error"] is None
    assert all(item["passed"] and item["expected"] == item["actual"] and len(item["actual"]) == 64 and item["first_byte"] is None for item in items)
    assert len(items) == 1806
    field_names = ["S0", "H0", "Q", "K", "full_conv", "beta", "decay", "prepared_history", "readout_bf16", "readout_fp32"]
    field_sizes = [3145728, 61440, 16384, 16384, 40960, 192, 384, 61440, 24576, 49152]
    assert len(gate["captured_layers"]) == 48
    for ordinal, layer in enumerate(gate["captured_layers"]):
        physical = ordinal + ordinal // 3
        assert layer["ordinal"] == ordinal and layer["physical_layer"] == physical
        assert [field["name"] for field in layer["fields"]] == field_names
        assert [field["bytes"] for field in layer["fields"]] == field_sizes
        assert all(len(field["sha256"]) == 64 for field in layer["fields"])
        for suffix in ["independent_base_S0", "independent_base_H0", "record0", "record1", "record2", "record3", "record_projected_rows", "independent_delta", "prefix0", "history_prefix0", "readout_fp32", "readout_bf16", "full_final_state", "full_final_history"]:
            assert names.count(f"layer{physical}/{suffix}") == 1
    assert report["all_passed"] is False and report["native_mtp_admitted"] is False
    assert report["cases"][0]["verify_input"] == [760, 9663]
    assert json.loads((root / "workload-exit.json").read_text())["rc"] == 1
    assert json.loads((root / "strict-check-exit.json").read_text())["rc"] == 1
    assert json.loads((root / "observation-check-exit.json").read_text())["rc"] == 0
    cleanup = json.loads((root / "cleanup.json").read_text())
    assert cleanup["owned_groups_reaped_before_restore"] and cleanup["health200"] and cleanup["exact_states_restored"]
    started = json.loads((root / "workload-started.json").read_text())
    assert started["invocations"] == 1
    result = {"passed": True, "gpu_invocations": 1, "gate_status": gate["status"], "required_counts": gate["state_history_comparisons"], "all_comparisons": len(items), "capture_layers": 48, "capture_fields": 480, "endpoint_checks": 672, "case_passed": [case["passed"] for case in report["cases"]], "legacy_all_passed": report["all_passed"], "first_failure": None, "retention_error": None, "independent_numeric_replay": "NOTRUN: passing arrays are not serialized", "cleanup": cleanup, "report_bytes": (root / "depth1-off.json").stat().st_size, "report_sha256": hashlib.sha256((root / "depth1-off.json").read_bytes()).hexdigest()}
    with (root / "final-cpu-audit.json").open("x") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
