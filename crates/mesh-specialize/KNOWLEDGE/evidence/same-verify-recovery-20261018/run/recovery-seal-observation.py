#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 -B recovery-seal-observation.py ROOT, after observer exit.
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def main() -> None:
    root = Path(sys.argv[1])
    assert (root / "observer-exited").exists()
    unit = "same-verify-observation-" + root.name.rsplit(".", 1)[1] + ".service"
    unit_final = subprocess.run(["systemctl", "--user", "show", unit, "-p", "MainPID", "-p", "ActiveState", "-p", "SubState", "-p", "Result", "-p", "ExecMainStatus"], capture_output=True, text=True, check=True).stdout
    assert "MainPID=0" in unit_final
    (root / "unit-final.txt").write_text(unit_final)
    groups = json.loads((root / "owned-pgids.json").read_text()) if (root / "owned-pgids.json").exists() else []
    remaining = []
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            try:
                if os.getpgid(int(entry.name)) in groups:
                    remaining.append(int(entry.name))
            except ProcessLookupError:
                continue
    (root / "owned-pgids-final.json").write_text(json.dumps({"owned": groups, "remaining": remaining}, indent=2) + "\n")
    assert not remaining
    services = subprocess.run(["systemctl", "--user", "show", "ninfer-qwen38.service", "battlecity-comfy.service", "-p", "Id", "-p", "ActiveState", "-p", "SubState", "-p", "MainPID"], capture_output=True, text=True, check=True).stdout
    (root / "services-final.txt").write_text(services)
    health = subprocess.run(["curl", "-sS", "--max-time", "5", "-o", str(root / "health-final.body"), "-w", "%{http_code}", "http://127.0.0.1:1235/health"], capture_output=True, text=True)
    (root / "health-final.json").write_text(json.dumps({"rc": health.returncode, "http_status": health.stdout, "stderr": health.stderr}, indent=2) + "\n")
    assert health.returncode == 0 and health.stdout == "200"
    before = json.loads((root / "preservation-before.json").read_text())
    after = {}
    for name in before:
        with Path(name).open("rb") as stream:
            after[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    (root / "final-preservation.json").write_text(json.dumps({"equal": before == after, "files": len(before), "differences": [name for name in before if before[name] != after[name]]}, indent=2) + "\n")
    assert before == after
    files = sorted(path for path in root.rglob("*") if path.is_file())
    lines = []
    for path in files:
        with path.open("rb") as stream:
            lines.append(hashlib.file_digest(stream, "sha256").hexdigest() + "  " + str(path.relative_to(root)))
    with (root / "receipt.sha256").open("x") as output:
        output.write("\n".join(lines) + "\n")
    for path in files + [root / "receipt.sha256"]:
        path.chmod(0o444)
    for path in sorted((path for path in root.rglob("*") if path.is_dir()), reverse=True):
        path.chmod(0o555)
    root.chmod(0o555)
    print(json.dumps({"root": str(root), "receipt_sha256": hashlib.sha256((root / "receipt.sha256").read_bytes()).hexdigest(), "files": len(files), "preserved_files": len(before), "unit": unit_final, "services": services, "health": health.stdout}))


if __name__ == "__main__":
    main()
