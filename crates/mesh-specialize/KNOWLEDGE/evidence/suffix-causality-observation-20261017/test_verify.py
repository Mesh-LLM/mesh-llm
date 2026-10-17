# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
# How to run: python3 -B test_verify.py. Owned temporary copies are removed automatically.
"""Exercise verifier rejection through its CLI without modifying package originals."""
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main() -> None:
    root = Path(__file__).resolve().parent
    results = []
    with tempfile.TemporaryDirectory(prefix="suffix-evidence-") as temporary:
        for scenario in ["intact", "changed", "missing", "extra", "symlink", "manifest"]:
            copied = Path(temporary) / scenario
            shutil.copytree(root, copied)
            target = copied / "originals/R/workload-exit.json"
            if scenario == "changed":
                target.write_bytes(target.read_bytes() + b" ")
            if scenario == "missing":
                target.unlink()
            if scenario == "extra":
                (copied / "unlisted").write_bytes(b"unexpected")
            if scenario == "symlink":
                target.unlink()
                target.symlink_to(root / "originals/R/workload-exit.json")
            if scenario == "manifest":
                seal = copied / "MANIFEST.tsv"
                seal.write_text(seal.read_text().replace("originals/R/workload-exit.json", "../escape", 1))
            result = subprocess.run([sys.executable, "-B", str(root / "verify.py"), str(copied)], capture_output=True, text=True)
            expected_success = scenario == "intact"
            if (result.returncode == 0) != expected_success or (not expected_success and "FAIL:" not in result.stderr):
                raise SystemExit(f"Unexpected {scenario}: {result.returncode} {result.stdout} {result.stderr}")
            results.append(f"{scenario}={result.returncode}")
    print("PASS: " + ", ".join(results))


if __name__ == "__main__":
    main()
