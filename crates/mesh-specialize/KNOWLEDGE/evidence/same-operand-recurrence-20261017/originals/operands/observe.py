# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 -B observe.py REPORT, only after the one workload exits.
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "layer00-gdn-observation-20261017.CHtelv"
report = json.loads(Path(sys.argv[1]).read_text())
comparisons = {}
for name in ["layer00-gdn-observation-20261017.CHtelv", "target-recovery-eager-20261017.5WSFKJ"]:
    prior = json.loads((ROOT.parent / name / "depth1-off.json").read_text())
    differences = {key: {"prior": prior[key], "current": report.get(key)} for key in prior if prior[key] != report.get(key)}
    comparisons[name] = {"full_cases_equal": prior["cases"] == report.get("cases"), "prior_cases": prior["cases"], "current_cases": report.get("cases"), "all_original_fields_equal": not differences, "differences": differences}
(ROOT / "full-strict-comparisons.json").write_text(json.dumps(comparisons, indent=2) + "\n")
diagnostic = report.get("layer00_diagnostic", {})
data = diagnostic.get("report", {})
nested = data.get("recurrence_operands", {})
operands = nested.get("report", {})
errors: list[str] = []


def require(condition: bool, label: str) -> None:
    if not condition:
        errors.append(label)


require(all(item["full_cases_equal"] for item in comparisons.values()), "strict case objects differ")
require(report.get("all_passed") is False and report.get("native_mtp_admitted") is False, "strict failure/admission")
for mode in ["decode_graph", "verify_graph"]:
    require(report["stream_forward"][mode]["mode"] == "off", mode)
require(diagnostic.get("status") == "complete", "layer00 diagnostic ERROR")
require(nested.get("status") == "complete", "recurrence operand ERROR")
require(operands.get("status") == "valid_observation", "recurrence operand INVALID")
endpoints = operands.get("endpoints", [])
require(len(endpoints) == 4, "four paused endpoints required")
for label, endpoint in zip(["A", "A2", "B", "R"], endpoints):
    require(endpoint["equal"] is True, label + " endpoint")
    for region in ["history", "recurrent", "hidden"]:
        require(endpoint[region]["equal_bits"] is True and endpoint[region]["mismatched_bytes"] == 0, label + " " + region)
    require(endpoint["cursor"]["equal"] is True and endpoint["poison"]["equal"] is True, label + " cursor/poison")
if not errors:
    namespace = {"__file__": str(ROOT / "observe.py"), "__name__": "__main__"}
    try:
        exec(compile((OLD / "observe.py").read_text(), str(OLD / "observe.py"), "exec"), namespace)
    except SystemExit as result:
        require(result.code == 0, "original diagnostic observation checker")
    for comparison in ["A_B_row0", "A_R_row0", "A2_B_row1", "A2_R_row1", "B_R_row0", "B_R_row1"]:
        require(set(operands[comparison]) == {"K", "V", "beta", "decay"}, comparison + " operands")
        if comparison.startswith("B_R"):
            require(all(value["equal_bits"] is True for value in operands[comparison].values()), comparison + " neutrality")
result = {"status": "VALID" if not errors else "INVALID/ERROR", "passed": not errors, "errors": errors, "nested_diagnostic": nested, "strict_cases_equal": {key: value["full_cases_equal"] for key, value in comparisons.items()}, "row1_limitation": "sequential M1 and batched M2 have different recurrence-entry state trajectories", "independent_recurrent_raw_readback": False}
(ROOT / "operand-observation-check.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
print(json.dumps({key: value for key, value in result.items() if key != "nested_diagnostic"}))
sys.exit(0 if not errors else 1)
