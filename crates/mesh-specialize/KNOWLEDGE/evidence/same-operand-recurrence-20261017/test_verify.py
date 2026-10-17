# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# How to run: /opt/homebrew/bin/python3 -B test_verify.py
"""Exercise verifier failures using only owned disposable package copies."""
import json
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
with tempfile.TemporaryDirectory(prefix="same-operand-tamper-") as directory:
    copy = Path(directory) / "package"
    shutil.copytree(ROOT, copy)
    for path in copy.rglob("*"):
        path.chmod(0o700 if path.is_dir() else 0o600)
    copy.chmod(0o700)
    command = [sys.executable, "-B", str(ROOT / "verify.py"), str(copy)]
    clean = subprocess.run(command, capture_output=True, text=True)
    if clean.returncode:
        raise SystemExit(clean.stdout + clean.stderr)
    target = copy / "originals/R/workload-verdict.json"
    original = target.read_bytes()
    trials = []
    for label in ["same-size-byte-tamper", "truncated-file", "missing-file", "extra-file"]:
        target.write_bytes(original)
        match label:
            case "same-size-byte-tamper":
                target.write_bytes(b"X" + original[1:])
            case "truncated-file":
                target.write_bytes(original[:-1])
            case "missing-file":
                target.unlink()
            case "extra-file":
                (copy / "extra").write_bytes(b"unsealed")
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode == 0:
            raise SystemExit("Tamper accepted: " + label)
        trials.append({"case": label, "exit": result.returncode, "stderr": result.stderr.strip()})
    (copy / "extra").unlink()
    target.write_bytes(original)
    summary_path = copy / "originals/R/final-summary.json"
    summary = json.loads(summary_path.read_bytes())
    summary["workload"]["rc"] = 0
    summary_path.write_text(json.dumps(summary))
    reseal = subprocess.run([sys.executable, "-B", str(copy / "seal.py")],
                            capture_output=True, text=True, check=True)
    semantic = subprocess.run(command, capture_output=True, text=True)
    if semantic.returncode == 0:
        raise SystemExit("Resealed changed original accepted")
    trials.append({"case": "resealed-original-tamper", "exit": semantic.returncode,
                   "stderr": semantic.stderr.strip(), "reseal_exit": reseal.returncode})
    inventory_path = copy / "inventory.json"
    inventory = json.loads(inventory_path.read_bytes())
    for entry in inventory["entries"]:
        if entry["local"] == "originals/R/final-summary.json":
            entry["bytes"] = summary_path.stat().st_size
            entry["sha256"] = hashlib.sha256(summary_path.read_bytes()).hexdigest()
    inventory_path.write_text(json.dumps(inventory))
    subprocess.run([sys.executable, "-B", str(copy / "seal.py")],
                   capture_output=True, text=True, check=True)
    semantic = subprocess.run(command, capture_output=True, text=True)
    if semantic.returncode == 0 or "strict vs diagnostic vs orchestration exits" not in semantic.stderr:
        raise SystemExit("Exit distinction was not enforced: " + semantic.stderr)
    trials.append({"case": "resealed-rebound-strict-exit-tamper", "exit": semantic.returncode,
                   "stderr": semantic.stderr.strip()})
    print(json.dumps({"clean_copy_exit": clean.returncode, "tamper_checks": trials,
                      "cleanup": "TemporaryDirectory removes only this owned copy on exit"}, indent=2))
