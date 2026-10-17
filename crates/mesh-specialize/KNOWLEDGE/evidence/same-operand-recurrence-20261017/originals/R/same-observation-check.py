# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 -B same-observation-check.py REPORT after the single workload.
import hashlib
import json
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parent
report = json.loads(Path(sys.argv[1]).read_text())
errors: list[str] = []
comparisons = {}
raw_arrays = {}


def require(condition: bool, label: str) -> None:
    if not condition:
        errors.append(label)


def decode(value: dict, label: str) -> bytes:
    data = bytes.fromhex(value["little_endian_hex"])
    require(len(data) == value["bytes"], label + " extent")
    require(hashlib.sha256(data).hexdigest() == value["sha256"], label + " digest")
    width = 2 if "bf16" in label else 4
    require(len(data) % width == 0, label + " alignment")
    words = struct.iter_unpack("<H" if width == 2 else "<I", data)
    mask = 0x7F80 if width == 2 else 0x7F800000
    require(all(word[0] & mask != mask for word in words), label + " finite/write coverage")
    raw_arrays[label] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    return data


def equal(left: bytes, right: bytes, label: str) -> bool:
    same = left == right
    comparisons[label] = {"equal_bits": same, "left_bytes": len(left), "right_bytes": len(right), "mismatched_bytes": sum(a != b for a, b in zip(left, right))}
    return same


strict = {}
for name in ["recurrence-operands-observation-20261017.j4VTIB", "target-recovery-eager-20261017.5WSFKJ"]:
    prior = json.loads((ROOT.parent / name / "depth1-off.json").read_text())
    strict[name] = {"full_cases_equal": prior["cases"] == report["cases"], "prior_cases": prior["cases"], "current_cases": report["cases"]}
    require(strict[name]["full_cases_equal"], name + " original strict cases")
(ROOT / "full-strict-comparisons.json").write_text(json.dumps(strict, indent=2) + "\n")
require(report["all_passed"] is False and report["native_mtp_admitted"] is False, "strict failure/admission")
require(report["prompt_tokens"] == 106 and report["depth"] == 1 and report["kv_dtype"] == "bf16", "frozen fixture")
for mode in ["decode_graph", "verify_graph"]:
    require(report["stream_forward"][mode]["mode"] == "off", mode)
outer = report["layer00_diagnostic"]
require(outer["status"] == "complete", "outer completion")
data = outer.get("report", {})
require(data.get("initial_states_equal_base") is True and data.get("required_neutrality_checks", {}).get("passed") is True, "initial/neutrality admission")
nested = data.get("recurrence_operands", {})
require(nested.get("status") == "complete", "operand completion")
operands = nested.get("report", {})
require(operands.get("status") == "valid_observation", "operand validity")
endpoints = operands.get("endpoints", [])
require(len(endpoints) == 4 and all(item["equal"] is True for item in endpoints), "four endpoint gates")
control = operands.get("same_operand_control", {})
require(control.get("status") in ["PASS", "FAIL"], "same operand INVALID/missing")
classification = {}
if control.get("status") in ["PASS", "FAIL"]:
    fixture = {key: decode(value, "fixture." + key) for key, value in control["fixture"].items()}
    results = control["raw_results"]
    runs = {key: {name: decode(value, key + "." + name) for name, value in results[key].items()} for key in ["M2", "O1", "M1_then_M1", "recorded_M2"]}
    state_size = 48 * 128 * 128 * 4
    expected_sizes = {"Q_fp32": 16384, "K_fp32": 16384, "conv_QKV_bf16_stride10240": 40960, "beta_bf16": 192, "decay_fp32": 384, "S0_fp32": state_size, "H0_bf16": 61440, "B_postprep_history_bf16": 61440}
    require({key: len(value) for key, value in fixture.items()} == expected_sizes, "all fixture extents")
    for name, run in runs.items():
        rows = 1 if name == "O1" else 2
        require({key: len(value) for key, value in run.items()} == {"state_fp32": state_size, "output_bf16": rows * 12288, "output_fp32": rows * 24576}, name + " result extents")
    prestate = decode(results["recorded_prestate_fp32"], "recorded_prestate_fp32")
    delta = decode(results["recorded_delta_fp32"], "recorded_delta_fp32")
    require(len(prestate) == state_size and len(delta) == 49152, "record extents")
    partition_checks = [equal(runs["M2"][key], runs["M1_then_M1"][key], "partition." + key) for key in runs["M2"]]
    for key in ["output_bf16", "output_fp32"]:
        partition_checks.append(equal(runs["O1"][key], runs["M2"][key][:len(runs["O1"][key])], "first_row." + key))
    record_checks = [equal(runs["M2"][key], runs["recorded_M2"][key], "record." + key) for key in runs["M2"]]
    record_checks.append(equal(prestate, fixture["S0_fp32"], "record.prestate"))
    folds = []
    require(len(results["fold_prefixes"]) == 2, "two fold prefixes")
    for index, fold in enumerate(results["fold_prefixes"]):
        state = decode(fold["state_fp32"], f"fold{index + 1}.state_fp32")
        history = decode(fold["history_bf16"], f"fold{index + 1}.history_bf16")
        rows = index + 1
        expected_history = fixture["H0_bf16"][rows * 20480:] + fixture["B_postprep_history_bf16"][20480:(rows + 1) * 20480]
        expected_state = runs["O1" if index == 0 else "M2"]["state_fp32"]
        state_equal = equal(state, expected_state, f"fold{rows}.state")
        history_equal = equal(history, expected_history, f"fold{rows}.history")
        folds.append(state_equal and history_equal)
    classification = {"ordinary_partition_equal": all(partition_checks), "record_equal": all(record_checks), "fold_prefix_equal": folds}
    for key, value in classification.items():
        require(control[key] == value, "independent classification " + key)
    failures = [name for name, passed in [("ordinary-partition", all(partition_checks)), ("record-only", all(record_checks)), ("fold-only", all(folds))] if not passed]
    require(control["failures"] == failures, "failure classification")
    require(control["status"] == ("FAIL" if failures else "PASS"), "status classification")
    for label in ["B_two_steps", "R_recorded_two_steps"]:
        require(hashlib.sha256(runs["M2"]["state_fp32"]).hexdigest() == data[label]["recurrent"]["sha256"], label + " endpoint digest")
result = {"status": "INVALID" if errors else control["status"], "errors": errors, "classification": classification, "comparisons": comparisons, "raw_array_checks": raw_arrays, "strict_cases_equal": {key: value["full_cases_equal"] for key, value in strict.items()}, "actual_stream": report["stream_forward"], "selectors": data.get("schedules"), "native_mtp_admitted": report["native_mtp_admitted"], "source_bound_checks": ["all-owner immutable inputs, scratch padding, prior output preservation, pointer disjointness and per-launch write coverage are enforced by bound same_retention/same_boundary source; intermediate owner arrays are not retained", "B/R recurrent endpoint raw bytes are not retained outside scratch; compared via recorded endpoint digests"]}
(ROOT / "independent-observation.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
print(json.dumps(result, indent=2))
sys.exit(2 if errors else (1 if control["status"] == "FAIL" else 0))
