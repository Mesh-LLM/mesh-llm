#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# How to run: python3 -B extract.py FULL_REPORT > derived-normalization.json
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Final

REPORT_SHA: Final = "6cbd2e11084f8b6ccedc5ccff4f99946e6db55935e5bfbd752a4ff642b7b29cf"


def extract(path: Path) -> bytes:
    report = path.read_bytes()
    if len(report) != 56152668 or hashlib.sha256(report).hexdigest() != REPORT_SHA:
        raise OSError("Full report identity mismatch")
    data = json.loads(report)
    outer = data["layer00_diagnostic"]["report"]
    derived = {
        "full_report_sha256": REPORT_SHA,
        "full_report_bytes": len(report),
        "normalization_observation": outer["normalization_observation"],
        "all_passed": data["all_passed"],
        "native_mtp_admitted": data["native_mtp_admitted"],
        "cases": data["cases"],
        "required_neutrality_checks": outer["required_neutrality_checks"],
    }
    return (json.dumps(derived, separators=(",", ":"), allow_nan=False) + "\n").encode()


if __name__ == "__main__":
    sys.stdout.buffer.write(extract(Path(sys.argv[1])))
