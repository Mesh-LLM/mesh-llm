# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 -B seal.py after the owned service and observer have exited.
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(name: str):
    return json.loads((ROOT / name).read_text())


assert not (ROOT / "receipt.sha256").exists()
unit = subprocess.run(["systemctl", "--user", "show", "recurrence-operands-observation-j4VTIB.service", "-p", "MainPID", "-p", "SubState", "-p", "ExecMainStatus"], capture_output=True, text=True, check=True)
assert "MainPID=0\n" in unit.stdout and "SubState=exited\n" in unit.stdout and "ExecMainStatus=0\n" in unit.stdout
assert load("workload-started.json")["invocations"] == 1
assert load("workload-exit.json")["rc"] == load("strict-check-exit.json")["rc"] == 1
assert load("observation-check-exit.json")["rc"] == load("orchestration-exit.json")["rc"] == 0
assert all(load("cleanup.json")[field] is True for field in ["owned_groups_reaped_before_restore", "health200", "exact_states_restored"])
before = load("preservation-before.json")
after = {name: digest(Path(name)) for name in before}
assert before == after == load("preservation-after.json")
(ROOT / "final-preservation.json").write_text(json.dumps({"passed": True, "files": len(after)}, indent=2) + "\n")
invocation = load("depth1-off.invocation.json")
model = invocation["argv"][4]
model_hash = digest(Path(model))
assert model_hash == "74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82"
(ROOT / "model-after.sha256").write_text(f"{model_hash}  {model}\n")
health = subprocess.run(["curl", "--max-time", "10", "-sS", "-o", str(ROOT / "health-final.body"), "-w", "%{http_code}", "http://127.0.0.1:1235/health"], capture_output=True, text=True)
(ROOT / "health-final.json").write_text(json.dumps({"rc": health.returncode, "status": health.stdout, "stderr": health.stderr}) + "\n")
assert health.returncode == 0 and health.stdout == "200"
report = load("depth1-off.json")
data = report["layer00_diagnostic"]["report"]
operands = data["recurrence_operands"]["report"]
assert load("operand-observation-check.json")["status"] == "VALID"
assert data["initial_states_equal_base"] is True and data["required_neutrality_checks"]["passed"] is True
rows = []
for pair in ["A_B_row0", "A_R_row0", "A2_B_row1", "A2_R_row1", "B_R_row0", "B_R_row1"]:
    for name in ["K", "V", "beta", "decay"]:
        value = operands[pair][name]
        first = value["first_difference"]
        coordinate = next((item["coordinates"] for item in value["neighborhood"] if first and item["index"] == first["index"]), None)
        rows.append({"comparison": pair, "operand": name, **value, "first_coordinates": coordinate})
(ROOT / "operand-rows.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
comparison = load("full-strict-comparisons.json")
summary = {"root": str(ROOT), "invocations": 1, "workload_rc": 1, "strict_checker_rc": 1, "observation_checker_rc": 0, "orchestration_rc": 0, "observation": "VALID", "cases_equal": {name: value["full_cases_equal"] for name, value in comparison.items()}, "differing_top_fields": {name: list(value["differences"]) for name, value in comparison.items()}, "all_passed": report["all_passed"], "native_mtp_admitted": report["native_mtp_admitted"], "cleanup": load("cleanup.json"), "services_before": load("services-before.json"), "services_after": load("services-after.json"), "preserved_files": len(after), "owned_pgids": load("owned-pgids.json"), "artifacts": load("artifact-bindings.json"), "report_sha256": digest(ROOT / "depth1-off.json"), "row1_limitation": operands["row1_state_trajectory"]}
(ROOT / "final-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
paths = sorted(path for path in ROOT.rglob("*") if path.is_file())
(ROOT / "receipt.sha256").write_text("".join(f"{digest(path)}  {path.relative_to(ROOT)}\n" for path in paths))
print(json.dumps(summary, indent=2))
print("manifest_sha256", digest(ROOT / "receipt.sha256"))
for row in rows:
    print(row["comparison"], row["operand"], "words/bytes", row["mismatched_words"], row["mismatched_bytes"], "nonfinite", row["nonfinite_pairs"], "maxabs/rel", row["finite_max_abs"], row["finite_max_relative"], "first", row["first_difference"], "coordinates", row["first_coordinates"])
