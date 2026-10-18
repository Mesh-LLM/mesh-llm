#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 recovery-check-test.py CHECKER. CPU fixtures only.
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def main() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        parent = Path(temporary)
        prior = parent / "suffix-causality-observation-20261017.MwlMc8"
        prior.mkdir()
        base = {"all_passed": False, "cases": [], "native_mtp_admitted": False}
        (prior / "depth1-off.json").write_text(json.dumps(base))
        for index, (status, attempted, passed, failed, rc) in enumerate([("FAIL", 0, 0, 0, 1), ("INVALID", 0, 0, 0, 2), ("FAIL", 1, 0, 1, 1), ("FAIL", 1, 1, 0, 2), ("PASS", 0, 0, 0, 2)]):
            root = parent / str(index)
            root.mkdir()
            comparison = {"name": "prefix1/layer0/state", "expected": "a", "actual": "b", "passed": False, "bytes": 4, "first_byte": 0}
            payload = b"\xff" * 4
            gate = {"status": status, "cause": "fixture" if status != "PASS" else None, "state_history_comparisons": {"required": 192, "attempted": attempted, "pass": passed, "fail": failed, "NOTRUN": 192 - attempted}, "comparisons": [comparison] if attempted else [], "captured_layers": [], "resources": None, "retention_error": None, "first_failure": {"available_raw": [{"name": "actual_state", "bytes": 4, "sha256": hashlib.sha256(payload).hexdigest(), "little_endian_hex": payload.hex()}]}}
            (root / "depth1-off.json").write_text(json.dumps({**base, "same_verify_recovery": gate}))
            result = subprocess.run([sys.executable, "-B", sys.argv[1], str(root)], capture_output=True, text=True)
            assert result.returncode == rc, result.stderr + result.stdout
            assert (root / "first-failure-actual_state.bin").read_bytes() == payload
            observed = json.loads((root / "independent-observation.json").read_text())
            assert observed["retained_arrays"][0]["float_validation"]["nonfinite_count"] == 1
        print("Five CPU cases passed: zero-count FAIL, INVALID, attempted FAIL, bad counter rejection, incomplete PASS rejection; nonfinite evidence retained.")


if __name__ == "__main__":
    main()
