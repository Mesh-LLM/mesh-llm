# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 -B normalization-check.py REPORT. Standard library only.
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parent
errors: list[str] = []


def require(condition: bool, label: str) -> None:
    if not condition:
        errors.append(label)


def digest(data: bytes):
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def compare(left: bytes, right: bytes):
    require(len(left) == len(right) == 10240, "comparison row extent")
    pairs = list(zip(struct.unpack("<5120H", left), struct.unpack("<5120H", right)))
    differing = [index for index, (a, b) in enumerate(pairs) if a != b]
    first = differing[0] if differing else None
    absolute = 0.0
    relative = 0.0
    nonfinite = 0
    for a, b in pairs:
        av = struct.unpack("<f", struct.pack("<I", a << 16))[0]
        bv = struct.unpack("<f", struct.pack("<I", b << 16))[0]
        if math.isfinite(av) and math.isfinite(bv):
            error = abs(av - bv)
            absolute = max(absolute, error)
            scale = max(abs(av), abs(bv))
            relative = max(relative, error / scale if scale else 0.0)
        else:
            nonfinite += 1
    neighborhood = [] if first is None else [
        {"index": index, "left_bits": pairs[index][0], "right_bits": pairs[index][1]}
        for index in range(max(0, first - 2), min(len(pairs), first + 3))]
    return {"left": digest(left), "right": digest(right), "word_bytes": 2,
            "mismatched_words": len(differing), "equal_bits": not differing,
            "mismatched_bytes": sum(a != b for a, b in zip(left, right)),
            "first_difference": None if first is None else {"index": first, "left_bits": pairs[first][0], "right_bits": pairs[first][1]},
            "nonfinite_pairs": nonfinite, "finite_max_abs": absolute,
            "finite_max_relative": relative, "neighborhood": neighborhood}


def main() -> int:
    report = json.loads(Path(sys.argv[1]).read_text())
    require(report["all_passed"] is False and report["native_mtp_admitted"] is False, "strict failure and native admission")
    invocation = json.loads((ROOT / "depth1-off.invocation.json").read_text())
    require(report["prompt_token_ids"] == [int(value) for value in invocation["argv"][6].split(",")], "exact token IDs")
    require(report["prompt_tokens"] == 106 and report["depth"] == 1 and report["kv_dtype"] == "bf16", "frozen configuration")
    require(report["stream_forward"]["split_attention"]["capacity"] == 108, "derived capacity")
    for key in ["decode_graph", "verify_graph"]:
        require(report["stream_forward"][key]["mode"] == "off", key)
    strict = {}
    for name in ["same-operand-observation-20261017.2blOQe", "recurrence-operands-observation-20261017.j4VTIB", "target-recovery-eager-20261017.5WSFKJ"]:
        prior = json.loads((ROOT.parent / name / "depth1-off.json").read_text())
        strict[name] = {"full_cases_equal": prior["cases"] == report["cases"], "original_cases": prior["cases"], "current_cases": report["cases"]}
        require(strict[name]["full_cases_equal"], name + " exact strict cases")
    (ROOT / "full-strict-comparisons.json").write_text(json.dumps(strict, indent=2) + "\n")
    outer = report["layer00_diagnostic"]
    require(outer["status"] == "complete", "layer00 outcome")
    data = outer["report"]
    require(data["initial_states_equal_base"] is True and data["required_neutrality_checks"]["passed"] is True, "admission and neutrality")
    prior = json.loads((ROOT.parent / "same-operand-observation-20261017.2blOQe/depth1-off.json").read_text())
    preserved = data["recurrence_operands"] == prior["layer00_diagnostic"]["report"]["recurrence_operands"]
    require(preserved, "existing recurrence and same-operand results exact preservation")
    nested = data["normalization_observation"]
    require(nested["status"] == "complete", "normalization outcome")
    observed = nested["report"]
    require(observed["status"] == "valid_observation", "normalization validity")
    require(len(observed["endpoints"]) == 4, "four endpoints")
    endpoint_checks = []
    for index, (endpoint, rows, control_name) in enumerate(zip(observed["endpoints"], [1, 1, 2, 2], ["A_one_step", "A2_sequential_two_steps", "B_two_steps", "R_recorded_two_steps"])):
        require(endpoint["equal"] is True, f"endpoint {index}")
        control = data[control_name]
        history = struct.pack("<" + "H" * len(control["history_bf16_bits"]), *control["history_bf16_bits"])
        for name, extent, expected in [("hidden", rows * 10240, control["carried_hidden"]), ("history", 61440, digest(history)), ("recurrent", 3145728, control["recurrent"])]:
            item = endpoint[name]
            require(item["equal_bits"] is True and item["left"] == item["right"] == expected and item["left"]["bytes"] == extent, f"endpoint {index} {name} controls")
            require(item["mismatched_words"] == item["mismatched_bytes"] == item["nonfinite_pairs"] == item["finite_max_abs"] == item["finite_max_relative"] == 0 and item["first_difference"] is None and item["neighborhood"] == [], f"endpoint {index} {name} exact statistics")
        require(endpoint["cursor"] == {"equal": True, "left": control["cursor_past"], "right": control["cursor_past"]}, f"endpoint {index} cursor")
        require(endpoint["poison"] == {"equal": True, "left": False, "right": False} and control["cursor_poisoned"] is False, f"endpoint {index} poison")
        endpoint_checks.append({"trajectory": control_name, "rows": rows, "exact_control": True})
    arrays = {}
    statistics = {}
    for name, rows in zip(["A", "A2", "B", "R"], [1, 1, 2, 2]):
        capture = observed["captures"][name]
        require(capture["shape"] == [rows, 5120], name + " shape")
        arrays[name] = {}
        for field in ["carried_input", "normalized"]:
            raw = capture[field]
            values = tuple(raw["bf16_bits"])
            binary = struct.pack("<" + "H" * len(values), *values)
            require(len(values) == rows * 5120 and bytes.fromhex(raw["little_endian_hex"]) == binary and raw["digest"] == digest(binary), name + "." + field + " lossless capture")
            nonfinite = sum(word & 0x7f80 == 0x7f80 for word in values)
            require(nonfinite == 0, name + "." + field + " finite coverage")
            arrays[name][field] = binary
            statistics[name + "." + field] = {**digest(binary), "words": len(values), "finite": len(values) - nonfinite, "nonfinite": nonfinite}
    comparisons = {}
    for label, left, right, rows in [("A_B_row0", "A", "B", [0, 0]), ("B_R_row0", "B", "R", [0, 0]), ("B_R_row1", "B", "R", [1, 1]), ("A2_B_row1", "A2", "B", [0, 1])]:
        actual = observed["comparisons"][label]
        require(actual["rows"] == rows, label + " row pairing")
        comparisons[label] = {"rows": rows, "different_state_trajectories": label == "A2_B_row1"}
        for field in ["carried_input", "normalized"]:
            result = compare(arrays[left][field][rows[0] * 10240:(rows[0] + 1) * 10240], arrays[right][field][rows[1] * 10240:(rows[1] + 1) * 10240])
            require(result == actual[field], label + "." + field + " independently recomputed full comparison")
            comparisons[label][field] = result
    result = {"status": "INVALID" if errors else "valid_observation", "errors": errors, "endpoints": endpoint_checks, "raw_capture_checks": statistics, "comparisons": comparisons, "strict_cases_exact": {name: value["full_cases_equal"] for name, value in strict.items()}, "prior_recurrence_same_operand_exact": preserved, "arithmetic_cause_inferred": False}
    (ROOT / "independent-observation.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 2 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
