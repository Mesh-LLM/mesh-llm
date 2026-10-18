# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 -B n5-observation-check.py ROOT. CPU only, standard library.
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import struct
import sys
from typing import Final, TypeAlias

Json: TypeAlias = None | bool | int | float | str | list["Json"] | dict[str, "Json"]
SIZES: Final = [3145728, 61440, 40960, 40960, 102400, 480, 960, 61440, 61440, 122880, 102400]
WIDTHS: Final = [4, 2, 4, 4, 2, 2, 4, 2, 2, 4, 2]
NAMES: Final = ["S0", "H0", "Q", "K", "full_conv", "beta", "decay", "prepared_history", "readout_bf16", "readout_fp32", "projected_qkv"]


def audit(report, prompt) -> list[str]:
    gate = report["same_verify_recovery"]
    errors: list[str] = []
    def require(condition: bool, label: str) -> None:
        if not condition:
            errors.append(label)
    require(report["depth"] == 4 and report["verify_rows"] == 5, "physical width")
    require(report["prompt_token_ids"] == prompt and len(prompt) == 106, "story106")
    require(report["pending_token"] == 760 and report["reference_greedy"][0] == 9662, "production pending/greedy")
    require(report["cases"][0]["accepted"] == 0 and report["cases"][0]["verify_input"] == [760, 9663, 9663, 9663, 9663], "actual production accepted0")
    comparisons = gate["comparisons"]
    required = [item for item in comparisons if re.fullmatch(r"prefix\d+/layer\d+/(state|history)", item["name"])]
    expected = [f"prefix{prefix}/layer{ordinal + ordinal // 3}/{component}" for prefix in range(1, 6) for ordinal in range(48) for component in ["state", "history"]]
    counts = gate["state_history_comparisons"]
    require(counts == {"required": 480, "attempted": len(required), "pass": sum(item["passed"] for item in required), "fail": sum(not item["passed"] for item in required), "NOTRUN": 480 - len(required)}, "counter consistency")
    require([item["name"] for item in required] == expected[:len(required)], "ordered 48x5xstate/history coverage")
    for item in comparisons:
        require(all(re.fullmatch(r"[0-9a-f]{64}", item[key]) for key in ["expected", "actual"]), "comparison digest format")
        require(item["passed"] == (item["expected"] == item["actual"]) and item["bytes"] > 0, "comparison hash/extent")
        require((item["first_byte"] is None) == item["passed"], "first-byte consistency")
        if item["first_byte"] is not None:
            require(0 <= item["first_byte"] < item["bytes"], "first-byte bounds")
    failed = [index for index, item in enumerate(comparisons) if not item["passed"]]
    require(not failed or failed == [len(comparisons) - 1], "stop after first mismatch")
    for item in required:
        require(item["bytes"] == (3145728 if item["name"].endswith("/state") else 61440), "required extent")
    for ordinal, layer in enumerate(gate["captured_layers"]):
        require(ordinal < 48 and layer["ordinal"] == ordinal and layer["physical_layer"] == ordinal + ordinal // 3, "capture physical identity")
        require([(field["name"], field["bytes"]) for field in layer["fields"]] == list(zip(NAMES, SIZES)), "11-field mapping")
        require(all(re.fullmatch(r"[0-9a-f]{64}", field["sha256"]) for field in layer["fields"]), "field digest")
    status = gate["status"]
    require(status in ["PASS", "FAIL", "INVALID", "NOTRUN"], "recognized status")
    require(not any(gate[key] for key in ["passing_arrays_retained", "independently_replayable_all_layers", "native_mtp_admitted", "model_quality_qualified", "safety_qualified", "performance_claim"]), "qualification limits")
    if status == "PASS":
        require(counts["pass"] == 480 and not gate["cause"] and not gate["first_failure"] and not gate["retention_error"] and not failed, "PASS terminal conditions")
        require(len(gate["captured_layers"]) == 48, "PASS captures")
        names = [item["name"] for item in comparisons]
        for label, count in [("U/base", 128), ("R/base", 128), ("U/R", 128), ("C/base", 128), ("U/C", 128), ("regenerated/base", 512), ("regenerated endpoint", 512)]:
            require(sum(name.startswith(label + "/layers.") for name in names) == count, "persistent neutrality " + label)
        for name in ["U/R/whole_initialized_hidden", "U/C/whole_initialized_hidden", "R/C/exports", "R/C/defined_record_hashes"]:
            require(names.count(name) == 1, name)
        for name in ["regenerated hidden", "regenerated exports", "regenerated defined_record_hashes"]:
            require(names.count(name) == 4, name)
        require(names.count("fold rejection immutable state") == 6, "rejected-fold immutability")
        for prefix in range(1, 6):
            for suffix in ["hidden isolation", "defined_record_hashes"]:
                require(names.count(f"fold{prefix}/{suffix}") == 1, "fold identity")
            for physical in range(3, 64, 4):
                for component in ["k", "v"]:
                    for suffix in (["base", "committed", "uncommitted"] if prefix < 5 else ["base", "committed"]):
                        require(names.count(f"prefix{prefix}/layers.{physical:02}.attention.{component}/{suffix}") == 1, "KV retention")
        for ordinal in range(48):
            physical = ordinal + ordinal // 3
            for suffix in ["independent_base_S0", "independent_base_H0", "record0", "record1", "record2", "record3", "record_projected_rows", "independent_delta", "prefix0", "history_prefix0", "readout_fp32", "readout_bf16", "full_final_state", "full_final_history"]:
                require(names.count(f"layer{physical}/{suffix}") == 1, "independent endpoint " + suffix)
        resource = gate["resources"]
        require(resource["physical_rows"] == 5 and resource["capture_bytes"] <= 192 * 1024**2, "capture bound")
        require(resource["host_layer_working_payload_limit_bytes"] == 64 * 1024**2 and resource["endpoint_working_payload_estimate_bytes"] <= 64 * 1024**2, "host working bound")
        require(resource["first_failure_raw_limit_bytes"] == 32 * 1024**2 and resource["extra_sessions_peak"] <= 2, "retention/session bounds")
        require(resource["measured_peak"] is False, "resource estimates not measured peaks")
    if status in ["FAIL", "INVALID"]:
        require(bool(gate["cause"]), "stopped gate cause")
    if status == "NOTRUN":
        require(counts["attempted"] == 0, "NOTRUN attempted")
    return errors


def main() -> int:
    root = Path(sys.argv[1])
    path = root / "depth4-off.json"
    raw = path.read_bytes()
    report = json.loads(raw)
    gate = report["same_verify_recovery"]
    errors = audit(report, json.loads((root / "prompt.json").read_text()))
    snapshot = json.loads((root / "legacy-snapshot.json").read_text())
    legacy_equal = snapshot == {key: report[key] for key in ["all_passed", "cases", "native_mtp_admitted"]}
    if not legacy_equal:
        errors.append("legacy report changed after snapshot")
    arrays = []
    first = gate["first_failure"]
    total = 0
    if first:
        for item in first.get("available_raw", []):
            payload = bytes.fromhex(item["little_endian_hex"])
            total += len(payload)
            assert total <= 32 * 1024**2, "raw evidence exceeds bound"
            assert re.fullmatch(r"[a-zA-Z0-9_]+", item["name"]), "unsafe evidence name"
            target = root / ("first-failure-" + item["name"] + ".bin")
            with target.open("xb") as output:
                output.write(payload)
            valid = len(payload) == item["bytes"] and hashlib.sha256(payload).hexdigest() == item["sha256"]
            if not valid:
                errors.append("raw evidence binding")
            arrays.append({"name": item["name"], "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest(), "binding_valid": valid})
        if total != first.get("raw_bytes", total):
            errors.append("raw byte accounting")
    result = {"status": gate["status"], "cause": gate["cause"], "counts": gate["state_history_comparisons"], "checker_errors": errors, "legacy_snapshot_equal": legacy_equal, "legacy_all_passed": report["all_passed"], "native_mtp_admitted": report["native_mtp_admitted"], "comparisons": len(gate["comparisons"]), "captured_layers": len(gate["captured_layers"]), "field_descriptors": sum(len(layer["fields"]) for layer in gate["captured_layers"]), "first_failure": {key: value for key, value in first.items() if key != "available_raw"} if first else None, "retained_arrays": arrays, "retention_error": gate["retention_error"], "resources": gate["resources"], "report_sha256": hashlib.sha256(raw).hexdigest(), "report_bytes": len(raw), "comparison_evidence": "source/report-bound comparisons; passing arrays not retained; not independently replayable numerical evidence", "source_only_conditions": "capture guards, address/session ownership, finite inputs, prepared-history derivation, immutable base, cursor/record consumption and cleanup are enforced by the bound source; not independently replayed by this checker"}
    with (root / "independent-observation.json").open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")
    print(json.dumps(result, indent=2))
    return 2 if errors else {"PASS": 0, "FAIL": 1, "INVALID": 2, "NOTRUN": 3}[gate["status"]]


if __name__ == "__main__":
    sys.exit(main())
