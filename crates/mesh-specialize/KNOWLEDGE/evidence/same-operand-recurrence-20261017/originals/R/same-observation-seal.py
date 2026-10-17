# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 -B same-observation-seal.py only after the unit exits.
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(name: str) -> dict:
    return json.loads((ROOT / name).read_text())


assert not (ROOT / "receipt.sha256").exists()
unit = subprocess.run(["systemctl", "--user", "show", "same-operand-observation-2blOQe.service", "-p", "MainPID", "-p", "SubState", "-p", "ExecMainStatus", "-p", "Result"], capture_output=True, text=True, check=True)
(ROOT / "unit-terminal.txt").write_text(unit.stdout)
assert "MainPID=0\n" in unit.stdout and "SubState=exited\n" in unit.stdout
before = load("preservation-before.json")
after = {name: digest(Path(name)) for name in before}
(ROOT / "final-preservation.json").write_text(json.dumps({"passed": before == after == load("preservation-after.json"), "files": len(after)}, indent=2) + "\n")
invocation = load("depth1-off.invocation.json")
frozen = load("frozen-invocation.json")
report = load("depth1-off.json")
expected_argv = list(frozen["argv"])
expected_argv[0] = str(ROOT.parent / "same-operand-repaired-20261017.fCj7Wq/bundle/xtask")
expected_argv[10] = str(ROOT.parent / "same-operand-repaired-20261017.fCj7Wq/bundle/probes.ptx")
expected_argv[14] = str(ROOT / "depth1-off.json")
tokens = [int(value) for value in invocation["argv"][6].split(",")]
input_binding = {"argv_matches_only_allowed_path_changes": invocation["argv"] == expected_argv, "environment_exactly_frozen": invocation["env"] == frozen["env"], "cwd_exactly_frozen": invocation["cwd"] == frozen["cwd"], "reported_token_ids_match": report["prompt_token_ids"] == tokens, "token_count": len(tokens), "derived_capacity": report["stream_forward"]["split_attention"]["capacity"], "prompt_file_sha256": digest(ROOT / "prompt.json"), "invocation_sha256": digest(ROOT / "depth1-off.invocation.json")}
(ROOT / "input-bindings.json").write_text(json.dumps(input_binding, indent=2) + "\n")
assert all(input_binding[key] for key in ["argv_matches_only_allowed_path_changes", "environment_exactly_frozen", "cwd_exactly_frozen", "reported_token_ids_match"])
assert len(tokens) == 106 and input_binding["derived_capacity"] == 108
model_hash = digest(Path(invocation["argv"][4]))
(ROOT / "model-after.sha256").write_text(model_hash + "  " + invocation["argv"][4] + "\n")
health = subprocess.run(["curl", "--max-time", "10", "-sS", "-o", str(ROOT / "health-final.body"), "-w", "%{http_code}", "http://127.0.0.1:1235/health"], capture_output=True, text=True)
(ROOT / "health-final.json").write_text(json.dumps({"rc": health.returncode, "status": health.stdout, "stderr": health.stderr}) + "\n")
summary = {"root": str(ROOT), "invocations": load("workload-started.json")["invocations"], "workload": load("workload-exit.json"), "strict_checker": load("strict-check-exit.json"), "observation_checker": load("observation-check-exit.json"), "orchestration": load("orchestration-exit.json"), "cleanup": load("cleanup.json"), "services_before": load("services-before.json"), "services_after": load("services-after.json"), "preservation": load("final-preservation.json"), "health": load("health-final.json"), "model_sha256": model_hash, "report_sha256": digest(ROOT / "depth1-off.json")}
observation = load("independent-observation.json") if (ROOT / "independent-observation.json").exists() else {"status": "INVALID", "errors": ["checker did not complete"]}
summary["diagnostic"] = {key: observation[key] for key in ["status", "errors"]}
summary["classification"] = observation.get("classification")
(ROOT / "final-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
paths = sorted(path for path in ROOT.rglob("*") if path.is_file())
(ROOT / "receipt.sha256").write_text("".join(f"{digest(path)}  {path.relative_to(ROOT)}\n" for path in paths))
print(json.dumps(summary, indent=2))
print("manifest_sha256", digest(ROOT / "receipt.sha256"))
subprocess.run(["chmod", "-R", "a-w", str(ROOT)], check=True)
assert summary["invocations"] == 1
assert summary["preservation"]["passed"] and health.returncode == 0 and health.stdout == "200"
assert model_hash == "74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82"
