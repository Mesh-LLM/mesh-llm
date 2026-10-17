# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 -B normalization-seal.py ROOT, after final unit exit.
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

root = Path(sys.argv[1])
unit = "normalization-observation-" + root.name.rsplit(".", 1)[1] + ".service"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(name: str):
    return json.loads((root / name).read_text())


assert not (root / "receipt.sha256").exists()
terminal = subprocess.run(["systemctl", "--user", "show", unit, "-p", "MainPID", "-p", "SubState", "-p", "ExecMainStatus", "-p", "Result"], capture_output=True, text=True, check=True)
(root / "unit-terminal.txt").write_text(terminal.stdout)
assert "MainPID=0\n" in terminal.stdout and (root / "observer-exited").exists()
before = load("preservation-before.json")
independent = {name: digest(Path(name)) for name in before}
preserved = before == independent == load("preservation-after.json")
(root / "final-preservation.json").write_text(json.dumps({"passed": preserved, "files": len(independent), "independent_after": independent}, indent=2) + "\n")
local_before = load("local-full-before.json")
local_after = load("local-full-after.json")
assert local_before == local_after
invocation = load("depth1-off.invocation.json")
frozen = load("frozen-invocation.json")
expected = list(frozen["argv"])
build = root.parent / "normalization-boundary-20261017.UmGwP9"
expected[0] = str(build / "bundle/xtask")
expected[10] = str(build / "bundle/probes.ptx")
expected[14] = str(root / "depth1-off.json")
bindings = {"argv_only_binary_ptx_output_paths_changed": invocation["argv"] == expected,
            "environment_exactly_frozen": invocation["env"] == frozen["env"],
            "cwd_exactly_frozen": invocation["cwd"] == frozen["cwd"],
            "full_local_sources_preserved": local_before == local_after,
            "full_source_paths": len(local_after), "owned_paths": load("local-diagnostic-sources.json"),
            "model_after_sha256": digest(Path(expected[4])), "ptx_after_sha256": digest(Path(expected[10])),
            "xtask_after_sha256": digest(Path(expected[0]))}
(root / "input-bindings.json").write_text(json.dumps(bindings, indent=2) + "\n")
health = subprocess.run(["curl", "--max-time", "10", "-sS", "-o", str(root / "health-final.body"), "-w", "%{http_code}", "http://127.0.0.1:1235/health"], capture_output=True, text=True)
(root / "health-final.json").write_text(json.dumps({"rc": health.returncode, "http_status": health.stdout, "stderr": health.stderr}) + "\n")
observation = load("independent-observation.json") if (root / "independent-observation.json").exists() else {"status": "INVALID", "errors": ["checker did not complete"]}
summary = {"root": str(root), "invocations": load("workload-started.json")["invocations"],
           "workload": load("workload-exit.json"), "strict": load("strict-check-exit.json"),
           "observation": load("observation-check-exit.json"), "orchestration": load("orchestration-exit.json"),
           "diagnostic_status": observation["status"], "diagnostic_errors": observation["errors"],
           "cleanup": load("cleanup.json"), "preserved": preserved, "bound_files": len(before),
           "full_local_sources_unchanged": local_before == local_after,
           "final_health_rc": health.returncode, "final_health_status": health.stdout,
           "report_bytes": (root / "depth1-off.json").stat().st_size, "report_sha256": digest(root / "depth1-off.json")}
(root / "final-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
paths = sorted(path for path in root.rglob("*") if path.is_file())
(root / "receipt.sha256").write_text("".join(f"{digest(path)}  {path.relative_to(root)}\n" for path in paths))
print(json.dumps(summary, indent=2))
print("receipt_sha256", digest(root / "receipt.sha256"))
subprocess.run(["chmod", "-R", "a-w", str(root)], check=True)
assert preserved and local_before == local_after and summary["invocations"] == 1
assert health.returncode == 0 and health.stdout == "200"
assert all(bindings[key] for key in ["argv_only_binary_ptx_output_paths_changed", "environment_exactly_frozen", "cwd_exactly_frozen"])
