# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# How to run: /opt/homebrew/bin/python3 -B seal.py
"""Seal only this newly collected package after final receipts are present."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
paths = sorted(path for path in ROOT.rglob("*") if path.is_file() and path.name != "package.tsv")
seal = ROOT / "package.tsv"
with seal.open("w") as stream:
    for path in paths:
        raw = path.read_bytes()
        stream.write(f"{hashlib.sha256(raw).hexdigest()}\t{len(raw)}\t{path.relative_to(ROOT)}\n")
print("package.tsv", seal.stat().st_size, hashlib.sha256(seal.read_bytes()).hexdigest())
