# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
# How to run: python3 -B compact.py
"""Deduplicate captured invocation metadata, preserving original-file hashes."""

import json
from pathlib import Path

root = Path(__file__).resolve().parent
inventory = [json.loads(line) for line in (root / "original-inventory.jsonl").read_text().splitlines()]
contents: list[str] = []
references: dict[str, int] = {}
for row in inventory:
    local = row.get("local", "")
    path = root / local
    metadata = "/raw/" in local and path.suffix != ".json"
    surplus = "/raw/" in local and path.suffix == ".json" and (
        "identity-00-" in local or ("candidate" not in local and ("identity-16-" in local or "identity-18-" in local))
    )
    if metadata:
        text = path.read_text()
        if text not in contents:
            contents.append(text)
        references[row["path"]] = contents.index(text)
        row["aggregate"] = "raw-invocations.json"
    if metadata or surplus:
        path.unlink()
        row.pop("local")
        row["selected"] = False
        row["reason"] = "lossless deduplicated metadata aggregate" if metadata else "full report omitted for budget; other representative modes retained"
with (root / "raw-invocations.json").open("x") as stream:
    json.dump({"contents": contents, "original_path_to_content_index": references}, stream, separators=(",", ":"))
(root / "original-inventory.jsonl").write_text("\n".join(json.dumps(row, separators=(",", ":")) for row in inventory) + "\n")
print("Compacted", len(references), "raw invocation files")
