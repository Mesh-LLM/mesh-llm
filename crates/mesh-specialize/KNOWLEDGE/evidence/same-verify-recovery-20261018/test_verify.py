#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 -B test_verify.py. Mutates only unique owned temp copies.
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable

ROOT = Path(__file__).resolve().parent


def rewrite(path: Path, change: Callable) -> None:
    value = json.loads(path.read_bytes())
    change(value)
    path.write_text(json.dumps(value, allow_nan=False) + "\n")


def rebind(root: Path, name: str) -> None:
    raw = (root / name).read_bytes()
    rewrite(root / "manifest.json", lambda data: data["files"].__setitem__(name, {"bytes":len(raw),"sha256":hashlib.sha256(raw).hexdigest()}))


def semantic(root: Path, name: str, change: Callable) -> None:
    rewrite(root / name, change)
    rebind(root, name)


def main() -> None:
    cases = [
        ("comparison", lambda root: semantic(root, "derived/gate.json", lambda gate: gate["comparisons"][0].__setitem__("actual", "0" * 64))),
        ("count", lambda root: semantic(root, "derived/gate.json", lambda gate: gate["state_history_comparisons"].__setitem__("pass", 191))),
        ("legacy-relabel", lambda root: semantic(root, "derived/legacy-and-inputs.json", lambda legacy: legacy.__setitem__("all_passed", True))),
        ("capture-map", lambda root: semantic(root, "derived/gate.json", lambda gate: gate["captured_layers"][1].__setitem__("physical_layer", 0))),
        ("field-size", lambda root: semantic(root, "derived/gate.json", lambda gate: gate["captured_layers"][0]["fields"][0].__setitem__("bytes", 1))),
        ("ordered-requirement", lambda root: semantic(root, "derived/gate.json", lambda gate: gate["comparisons"].reverse())),
        ("limitation", lambda root: semantic(root, "derived/gate.json", lambda gate: gate.__setitem__("independently_replayable_all_layers", True))),
        ("missing", lambda root: (root / "run/workload-exit.json").unlink()),
        ("extra", lambda root: (root / "extra").write_bytes(b"extra")),
        ("extra-bytes", lambda root: (root / "run/workload-exit.json").write_bytes((root / "run/workload-exit.json").read_bytes() + b" ")),
        ("unsafe-path", lambda root: rewrite(root / "manifest.json", lambda manifest: manifest["files"].__setitem__("../escape", {"bytes":0,"sha256":hashlib.sha256(b"").hexdigest()}))),
        ("symlink", lambda root: (root / "link").symlink_to(root / "run/workload-exit.json")),
        ("duplicate-json", lambda root: (root / "manifest.json").write_text('{"schema":1,"schema":1,"files":{}}')),
        ("nonfinite-json", lambda root: (root / "manifest.json").write_text('{"schema":NaN,"files":{}}')),
    ]
    for name, mutate in cases:
        with tempfile.TemporaryDirectory(prefix="same-verify-tamper-") as owned:
            copy = Path(owned) / "package"
            shutil.copytree(ROOT, copy)
            for path in copy.rglob("*"):
                path.chmod(0o755 if path.is_dir() else 0o644)
            copy.chmod(0o755)
            mutate(copy)
            result = subprocess.run([sys.executable, "-B", str(ROOT / "verify.py"), str(copy)], capture_output=True, text=True, check=False)
            print(json.dumps({"case":name,"exit":result.returncode,"stdout":result.stdout,"stderr":result.stderr}))
            if result.returncode != 1:
                raise AssertionError((name, result.returncode))
    print(json.dumps({"tamper_cases":len(cases),"rejected":len(cases),"owned_temp_only":True}))


if __name__ == "__main__":
    main()
