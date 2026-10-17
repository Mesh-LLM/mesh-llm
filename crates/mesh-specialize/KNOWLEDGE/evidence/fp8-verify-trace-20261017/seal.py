# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
# How to run: python3 seal.py
"""Explicitly regenerate checksums, excluding package-inventory.json to avoid recursion."""

import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
rows = []
for path in sorted(root.rglob("*")):
    if path.is_file() and path != root / "package-inventory.json":
        data = path.read_bytes()
        rows.append({
            "path": str(path.relative_to(root)),
            "size_bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        })
(root / "package-inventory.json").write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
print(f"Sealed {len(rows)} files; inventory excludes only package-inventory.json")
