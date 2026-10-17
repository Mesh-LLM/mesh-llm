# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 -B observe.py REPORT, after the single workload exits.
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parent
EAGER = ROOT.parent / "target-recovery-eager-20261017.5WSFKJ"
report = json.loads(Path(sys.argv[1]).read_text())
old = json.loads((EAGER / "depth1-off.json").read_text())
differences = {key: {"eager": old[key], "diagnostic": report.get(key)} for key in old if old[key] != report.get(key)}
(ROOT / "original-strict-comparison.json").write_text(json.dumps({"all_original_fields_equal": not differences, "full_cases_equal": old["cases"] == report.get("cases"), "differences": differences, "eager_cases": old["cases"], "diagnostic_cases": report.get("cases"), "eager_all_passed": old["all_passed"], "diagnostic_all_passed": report.get("all_passed")}, indent=2) + "\n")
errors: list[str] = []


def require(condition: bool, label: str) -> None:
    if not condition:
        errors.append(label)


def comparison(value, label: str) -> None:
    require(type(value) is dict, label + ": object")
    width = value["word_bytes"]
    require(width in [2, 4], label + ": word width")
    for side in ["left", "right"]:
        record = value[side]
        require(type(record["bytes"]) is int and record["bytes"] > 0 and record["bytes"] % width == 0, label + ": bytes")
        require(len(record["sha256"]) == 64 and all(char in "0123456789abcdef" for char in record["sha256"]), label + ": digest")
    require(value["left"]["bytes"] == value["right"]["bytes"], label + ": extent equality")
    count = value["left"]["bytes"] // width
    mismatch = value["mismatched_words"]
    require(type(mismatch) is int and 0 <= mismatch <= count, label + ": mismatched words")
    require(type(value["mismatched_bytes"]) is int and mismatch <= value["mismatched_bytes"] <= mismatch * width, label + ": mismatched bytes")
    require(type(value["equal_bits"]) is bool and value["equal_bits"] == (mismatch == 0), label + ": equality")
    require(type(value["nonfinite_pairs"]) is int and 0 <= value["nonfinite_pairs"] <= count, label + ": explicit nonfinite count")
    for field in ["finite_max_abs", "finite_max_relative"]:
        require(type(value[field]) in [int, float] and math.isfinite(value[field]) and value[field] >= 0, label + ": finite numeric " + field)
    first = value["first_difference"]
    require((first is None) == (mismatch == 0), label + ": first difference")
    if mismatch:
        require(type(first["index"]) is int and 0 <= first["index"] < count and first["left_bits"] != first["right_bits"], label + ": first differing bits")
    require(type(value["neighborhood"]) is list and len(value["neighborhood"]) <= 5, label + ": bounded neighborhood")


def walk(value, label: str) -> None:
    if type(value) is dict:
        if "word_bytes" in value:
            comparison(value, label)
        else:
            for key, child in value.items():
                walk(child, label + "." + key)


require(report["schema_version"] == 1 and report["kind"] == "stream-native-mtp-verify-check", "strict schema")
require(report["depth"] == 1 and report["prompt_tokens"] == 106 and report["kv_dtype"] == "bf16", "frozen fixture")
require(report["all_passed"] is False, "strict failure preserved")
diagnostic = report["layer00_diagnostic"]
require(diagnostic["status"] == "complete", "diagnostic status: " + str(diagnostic))
if diagnostic["status"] == "complete":
    data = diagnostic["report"]
    for field in ["initial_states_equal_base", "cursors_unchanged", "observations_are_not_recovery_criteria"]:
        require(data[field] is True, field)
    for field in ["full_recorded_marker_created", "disposable_cursors_advanced", "intermediate_arena_readback", "timing_claim", "sanitizer_claim", "native_mtp_admitted"]:
        require(data[field] is False, field)
    require(data["required_neutrality_checks"]["passed"] is True, "required neutrality")
    observations = data["observations"]
    for field in ["input_A_B_row0", "input_A_R_row0", "input_B_R_both_rows"]:
        require(observations[field]["equal_bits"] is True, field)
    for region in ["history", "recurrent"]:
        require(data["required_neutrality_checks"]["recording_persistent_state"][region]["equal_bits"] is True, "B/R complete " + region)
    pending, greedy = report["pending_token"], report["reference_greedy"][0]
    histories = {}
    for label, tokens in [("base", []), ("A_one_step", [pending]), ("A2_sequential_two_steps", [greedy]), ("B_two_steps", [pending, greedy]), ("R_recorded_two_steps", [pending, greedy])]:
        capture = data[label]
        require(capture["tokens"] == tokens and capture["cursor_past"] == 106 and capture["cursor_poisoned"] is False, label + ": tokens/cursor")
        words = capture["history_bf16_bits"]
        require(len(words) == math.prod(data["shapes"]["history"]) and all(type(word) is int and 0 <= word < 65536 for word in words), label + ": complete history")
        histories[label] = b"".join(struct.pack("<H", word) for word in words)
        require(capture["recurrent"]["bytes"] == 4 * math.prod(data["shapes"]["recurrent"]), label + ": complete recurrent")
    for field, right in [("A2_B_same_two_tokens", "B_two_steps"), ("A2_R_same_two_tokens", "R_recorded_two_steps")]:
        value = observations[field]["history"]
        left_bytes, right_bytes = histories["A2_sequential_two_steps"], histories[right]
        require(value["left"]["sha256"] == hashlib.sha256(left_bytes).hexdigest() and value["right"]["sha256"] == hashlib.sha256(right_bytes).hexdigest(), field + ": independent history hash")
        require(value["mismatched_bytes"] == sum(left != right for left, right in zip(left_bytes, right_bytes)), field + ": independent history bytes")
        require(value["mismatched_words"] == sum(left != right for left, right in zip(data["A2_sequential_two_steps"]["history_bf16_bits"], data[right]["history_bf16_bits"])), field + ": independent history words")
    walk(data, "layer00")
    summary = {"pending": pending, "g1": greedy, "shapes": data["shapes"], "schedules": data["schedules"], "required_neutrality_checks": data["required_neutrality_checks"], "observations": observations}
    (ROOT / "observations-summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
result = {"passed": not errors, "errors": errors, "original_strict_fields_equal": not differences, "strict_all_passed": report["all_passed"], "report_sha256": hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest(), "recurrent_comparisons_are_source_bound_reports_not_independent_raw_readbacks": True}
(ROOT / "observation-check.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result))
sys.exit(0 if not errors else 1)
