#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 -B recovery-check.py OBSERVATION_ROOT. CPU only.
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
import sys
from typing import Final, TypeAlias

Json: TypeAlias = None | bool | int | float | str | list["Json"] | dict[str, "Json"]
SIZES: Final = [3145728, 61440, 16384, 16384, 40960, 192, 384, 61440, 24576, 49152]
WIDTHS: Final = [4, 2, 4, 4, 2, 2, 4, 2, 2, 4]
NAMES: Final = ["S0", "H0", "Q", "K", "full_conv", "beta", "decay", "prepared_history", "readout_bf16", "readout_fp32"]
EXCLUSIONS: Final = ["/request/ptx_path", "/model_source/startup_verification_seconds"]


def differences(pair: tuple[Json, Json], path: str = "") -> list[Json]:
    left, right = pair
    if left == right and type(left) is type(right):
        return []
    match left, right:
        case dict(), dict():
            result: list[Json] = []
            for key in sorted(set(left) | set(right)):
                if key not in left or key not in right:
                    result.append({"path": path + "/" + key, "prior": left.get(key), "current": right.get(key)})
                else:
                    result.extend(differences((left[key], right[key]), path + "/" + key))
            return result
        case list(), list():
            result = []
            if len(left) != len(right):
                result.append({"path": path, "prior_length": len(left), "current_length": len(right)})
            for index, values in enumerate(zip(left, right)):
                result.extend(differences(values, path + "/" + str(index)))
            return result
        case _:
            return [{"path": path, "prior": left, "current": right}]


def float_check(payload: bytes, width: int) -> dict[str, Json]:
    if not payload or len(payload) % width:
        return {"extent_valid": False}
    mask = 0x7F80 if width == 2 else 0x7F800000
    words = struct.iter_unpack("<H" if width == 2 else "<I", payload)
    bad = [index for index, (word,) in enumerate(words) if word & mask == mask]
    return {"extent_valid": True, "words": len(payload) // width, "nonfinite_count": len(bad), "first_nonfinite": bad[0] if bad else None}


def main() -> int:
    root = Path(sys.argv[1])
    raw_path = root / "depth1-off.json"
    report = json.loads(raw_path.read_bytes())
    gate = report["same_verify_recovery"]
    prior = json.loads((root.parent / "suffix-causality-observation-20261017.MwlMc8/depth1-off.json").read_bytes())
    previous_fields = {key: value for key, value in report.items() if key != "same_verify_recovery"}
    changed = differences((prior, previous_fields))
    unexpected = [item for item in changed if item["path"] not in EXCLUSIONS]
    legacy_equal = all(report[key] == prior[key] for key in ["all_passed", "cases", "native_mtp_admitted"])
    (root / "exact-prior-differences.json").write_text(json.dumps({"metadata_exclusions": EXCLUSIONS, "new_section_exclusion": "/same_verify_recovery", "differences": changed, "unexpected": unexpected, "legacy_exact": legacy_equal}, indent=2) + "\n")
    counts = gate["state_history_comparisons"]
    comparisons = gate["comparisons"]
    required = [item for item in comparisons if item["name"].startswith(("prefix1/layer", "prefix2/layer")) and item["name"].rsplit("/", 1)[-1] in ["state", "history"]]
    expected_names = [f"prefix{prefix}/layer{ordinal + ordinal // 3}/{component}" for prefix in [1, 2] for ordinal in range(48) for component in ["state", "history"]]
    errors = []
    if counts != {"required": 192, "attempted": len(required), "pass": sum(item["passed"] for item in required), "fail": sum(not item["passed"] for item in required), "NOTRUN": 192 - len(required)}:
        errors.append("counter inconsistency")
    if [item["name"] for item in required] != expected_names[:len(required)]:
        errors.append("required ordered prefix mismatch")
    failed = [index for index, item in enumerate(comparisons) if not item["passed"]]
    if failed and (len(failed) != 1 or failed[0] != len(comparisons) - 1):
        errors.append("comparison continued after first failure")
    for item in comparisons:
        if item["passed"] != (item["expected"] == item["actual"]) or item["bytes"] <= 0:
            errors.append("comparison hash/extent inconsistency: " + item["name"])
    arrays = []
    first = gate["first_failure"]
    if first:
        for item in first.get("available_raw", []):
            evidence_path = root / ("first-failure-" + item["name"] + ".bin")
            decoded = bytes.fromhex(item["little_endian_hex"])
            with evidence_path.open("xb") as output:
                output.write(decoded)
            sha = hashlib.sha256(decoded).hexdigest()
            valid = sha == item["sha256"] and len(decoded) == item["bytes"]
            arrays.append({"name": item["name"], "bytes": len(decoded), "sha256": sha, "binding_valid": valid})
            if not valid:
                errors.append("retained array hash/extent mismatch")
            if item["name"] in ["actual_state", "actual_history"]:
                arrays[-1]["float_validation"] = float_check(decoded, 4 if item["name"] == "actual_state" else 2)
            if item["name"] == "production_record_with_padding":
                cursor = 0
                fields = []
                allocated = [3145728, 61440, 40960, 960, 122880, 102400]
                defined = [3145728, 61440, 16384, 384, 49152, 40960]
                for name, capacity, size, width in zip(["S0", "H0", "K", "decay", "delta", "projected_rows"], allocated, defined, [4, 2, 4, 4, 4, 2]):
                    end = ((cursor + capacity + 255) // 256) * 256
                    field = decoded[cursor:cursor + size]
                    fields.append({"name": name, "offset": cursor, "bytes": len(field), "sha256": hashlib.sha256(field).hexdigest(), "float_validation": float_check(field, width), "unused_padding_valid": decoded[cursor + size:end] == b"\xff" * (end - cursor - size)})
                    cursor = end
                arrays[-1]["fields"] = fields
                arrays[-1]["expected_extent"] = cursor
                arrays[-1]["extent_valid"] = len(decoded) == cursor
            if item["name"] == "capture_layer_with_guards":
                cursor = 0
                fields = []
                for name, size, width in zip(NAMES, SIZES, WIDTHS):
                    offset = cursor + 256
                    field = decoded[offset:offset + size]
                    fields.append({"name": name, "offset": offset, "bytes": len(field), "sha256": hashlib.sha256(field).hexdigest(), "preceding_guard_valid": decoded[cursor:offset] == b"\xff" * 256, "float_validation": float_check(field, width)})
                    cursor = ((offset + size + 255) // 256) * 256
                arrays[-1]["fields"] = fields
                arrays[-1]["expected_extent"] = cursor + 256
                arrays[-1]["extent_valid"] = len(decoded) == cursor + 256
                arrays[-1]["trailing_guard_valid"] = decoded[cursor:] == b"\xff" * 256
    status = gate["status"]
    if status not in ["PASS", "FAIL", "INVALID", "NOTRUN"]:
        errors.append("unknown gate status")
    if unexpected or not legacy_equal:
        errors.append("prior diagnostics changed unexpectedly")
    if status == "PASS":
        names = [item["name"] for item in comparisons]
        obligations = ["U/R/whole_initialized_hidden", "U/C/whole_initialized_hidden", "R/C/exports", "R/C/defined_record_hashes", "fold1/hidden isolation", "fold2/hidden isolation", "regenerated hidden", "regenerated exports", "regenerated defined_record_hashes", "fold1/defined_record_hashes", "fold2/defined_record_hashes"]
        if counts["pass"] != 192 or len(gate["captured_layers"]) != 48 or gate["cause"] or gate["retention_error"] or first or failed or not all(name in names for name in obligations) or names.count("fold rejection immutable state") != 3:
            errors.append("PASS incomplete neutrality/cleanup coverage")
        for label in ["U/base", "R/base", "U/R", "C/base", "U/C", "regenerated endpoint"]:
            if sum(name.startswith(label + "/layers.") for name in names) != 128:
                errors.append("PASS persistent coverage: " + label)
        for prefix, suffixes in [(1, ["base", "committed", "uncommitted"]), (2, ["base", "committed"])]:
            for physical in range(3, 64, 4):
                for component in ["k", "v"]:
                    if not all(f"prefix{prefix}/layers.{physical:02}.attention.{component}/{suffix}" in names for suffix in suffixes):
                        errors.append("PASS incomplete KV retention")
    result = {"status": status, "cause": gate["cause"], "counts": counts, "checker_errors": errors, "legacy_exact": legacy_equal, "unexpected_prior_differences": len(unexpected), "comparison_count": len(comparisons), "last_comparison": comparisons[-1] if comparisons else None, "captured_layers_validated": len(gate["captured_layers"]), "first_failure": {key: value for key, value in first.items() if key != "available_raw"} if first else None, "retention_error": gate["retention_error"], "retained_arrays": arrays, "resources": gate["resources"], "raw_report_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(), "expected_arrays_not_serialized_by_product": True, "passing_arrays_not_retained": True, "native_mtp_admitted": report["native_mtp_admitted"]}
    with (root / "independent-observation.json").open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")
    print(json.dumps({key: value for key, value in result.items() if key != "retained_arrays"}, indent=2))
    return 2 if errors else {"PASS": 0, "FAIL": 1, "INVALID": 2, "NOTRUN": 3}[status]


if __name__ == "__main__":
    sys.exit(main())
