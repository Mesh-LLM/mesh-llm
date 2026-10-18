# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 -B n5-seal.py ROOT. Run only after owned unit and observer terminate.
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

root = Path(sys.argv[1])
def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def save(name: str, value) -> None:
    with (root / name).open("x") as output:
        json.dump(value, output, indent=2, allow_nan=False)
        output.write("\n")

unit = "n5-verify-observation-" + root.name.rsplit(".", 1)[1] + ".service"
unit_result = subprocess.run(["systemctl", "--user", "show", unit, "-p", "ActiveState", "-p", "SubState", "-p", "MainPID", "-p", "ExecMainStatus", "-p", "Result"], capture_output=True, text=True, check=True)
assert "MainPID=0\n" in unit_result.stdout and "ActiveState=inactive\n" in unit_result.stdout
assert (root / "observer-exited").exists()
(root / "unit-final.txt").write_text(unit_result.stdout)
groups = json.loads((root / "owned-pgids.json").read_text()) if (root / "owned-pgids.json").exists() else []
remaining = []
for entry in Path("/proc").iterdir():
    if entry.name.isdigit():
        try:
            if os.getpgid(int(entry.name)) in groups:
                remaining.append(int(entry.name))
        except ProcessLookupError:
            continue
save("owned-pgids-final.json", {"groups": groups, "remaining": remaining})
assert not remaining
initial = json.loads((root / "services-before.json").read_text())
states = {}
for service in initial:
    result = subprocess.run(["systemctl", "--user", "show", service, "-p", "Id", "-p", "ActiveState", "-p", "SubState", "-p", "MainPID"], capture_output=True, text=True, check=True)
    states[service] = dict(line.split("=", 1) for line in result.stdout.splitlines())
save("services-final.json", states)
assert all(states[service][key] == initial[service][key] for service in states for key in ["ActiveState", "SubState"])
result = subprocess.run(["curl", "-sS", "--max-time", "5", "-o", str(root / "health-final.body"), "-w", "%{http_code}", "http://127.0.0.1:1235/health"], capture_output=True, text=True)
save("health-final.json", {"rc": result.returncode, "http_status": result.stdout, "stderr": result.stderr})
assert result.returncode == 0 and result.stdout == "200"
before = json.loads((root / "preservation-before.json").read_text())
after = {path: digest(Path(path)) for path in before}
save("preservation-final.json", after)
assert before == after
build = root.parent / "n5-verify-recovery-20261018.1OOgEk"
owned = dict(line.split("  ", 1)[::-1] for line in (build / "owned-final.sha256").read_text().splitlines())
source = {name: digest(build / "src" / name) for name in owned}
save("source-final.json", source)
assert source == owned == json.loads((root / "local-source-bindings.json").read_text())
artifacts = json.loads((root / "artifact-bindings.json").read_text())
save("artifact-bindings-final.json", {path: digest(Path(path)) for path in artifacts})
assert all(digest(Path(path)) == sha for path, sha in artifacts.items())
report_path = root / "depth4-off.json"
report = json.loads(report_path.read_bytes())
legacy = {key: report[key] for key in ["all_passed", "cases", "native_mtp_admitted"]}
assert legacy == json.loads((root / "legacy-snapshot.json").read_text())
save("final-audit.json", {"owned_unit_terminal": True, "owned_groups_empty": True, "services_exact": True, "health200": True, "historical_files_unchanged": len(before), "source_files_match": len(owned), "artifact_bindings_match": True, "legacy_snapshot_exact": True, "workload_invocations": json.loads((root / "workload-started.json").read_text())["invocations"], "report_sha256": digest(report_path), "report_bytes": report_path.stat().st_size})
manifest = {str(path.relative_to(root)): {"sha256": digest(path), "bytes": path.stat().st_size} for path in sorted(root.rglob("*")) if path.is_file()}
save("manifest.json", manifest)
with (root / "receipt.sha256").open("x") as output:
    output.writelines(f'{item["sha256"]}  {name}\n' for name, item in manifest.items())
    output.write(f'{digest(root / "manifest.json")}  manifest.json\n')
print(json.dumps({"root": str(root), "manifest_sha256": digest(root / "manifest.json"), "receipt_sha256": digest(root / "receipt.sha256"), "report_sha256": digest(report_path), "gate": report["same_verify_recovery"]["status"]}, indent=2))
for path in root.rglob("*"):
    path.chmod(0o555 if path.is_dir() else 0o444)
root.chmod(0o555)
