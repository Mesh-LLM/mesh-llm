# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
# How to run: python3 -B seal.py
"""Seal this local capture; never run archived evidence producers."""

import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
inventory_path = root / "original-inventory.jsonl"
rows = [json.loads(line) for line in inventory_path.read_text().splitlines()]
for row in rows:
    local = row.get("local", "")
    if local in {"remote/qa-a/SHA256SUMS", "remote/qa-a/report-console.json", "remote/qa-a/report-error.log"}:
        (root / local).unlink()
        row.pop("local")
        row["selected"] = False
        row["reason"] = "redundant seal/report output: original hash retained, final bindings/stats captured"
inventory_path.write_text("\n".join(json.dumps(row, separators=(",", ":")) for row in rows) + "\n")
finding = root.parent.parent / "findings/mtp-stack-launch-args-20261017.md"
with (root / "fixed-local-source.json").open("x") as stream:
    json.dump({"path": str(finding), "bytes": finding.stat().st_size, "sha256": hashlib.sha256(finding.read_bytes()).hexdigest(), "reviewer_status": "PENDING"}, stream, indent=2)
files = sorted(path for path in root.rglob("*") if path.is_file() and path.name != "MANIFEST.tsv")
with (root / "MANIFEST.tsv").open("x") as stream:
    for path in files:
        stream.write(f"{hashlib.sha256(path.read_bytes()).hexdigest()}\t{path.stat().st_size}\t{path.relative_to(root).as_posix()}\n")
print("Sealed", len(files) + 1, "files", sum(path.stat().st_size for path in files) + (root / "MANIFEST.tsv").stat().st_size, "bytes")
