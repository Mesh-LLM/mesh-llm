# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
# How to run: python3 collect.py
"""Collect read-only archive bytes; refuse replacement of an existing collection."""

import hashlib
import json
from pathlib import Path
import shlex
import subprocess
from typing import Final

HOST: Final = "carrack.patio51.com"
REMOTE: Final = "/home/ndizazzo/dev/mesh/worktrees/fp8-verify-trace-20261017.JGftTh"
ROOT: Final = Path(__file__).resolve().parent
SCAN: Final = '''import hashlib,json,pathlib,stat
r=pathlib.Path(REMOTE)
rows=[]
for p in sorted(r.rglob("*")):
    if stat.S_ISREG(p.lstat().st_mode):
        with p.open("rb") as stream:
            digest=hashlib.file_digest(stream,"sha256").hexdigest()
        rows.append(dict(relative_path=str(p.relative_to(r)),absolute_path=str(p),sha256=digest,size_bytes=p.stat().st_size))
print(json.dumps(rows,sort_keys=True))
'''


def snapshot() -> str:
    """Hash every regular original without executing archived programs."""
    code = "REMOTE=" + repr(REMOTE) + "\n" + SCAN
    return subprocess.run(
        ["ssh", HOST, "python3 -c " + shlex.quote(code)],
        check=True, capture_output=True, text=True,
    ).stdout


def main() -> None:
    """Create receipts once, retaining original checksum failures verbatim."""
    destination = ROOT / "originals"
    destination.mkdir(exist_ok=False)
    before = snapshot()
    rows = json.loads(before)
    selected = []
    for row in rows:
        name = row["relative_path"]
        excluded = (
            name.endswith((".sqlite", ".nsys-rep", ".pyc"))
            or name == "tokens.csv"
            or row["size_bytes"] > 500_000
        )
        row["local_path"] = None if excluded else "originals/" + name
        row["exclusion_reason"] = (
            "Raw trace/database, generated cache, frozen token fixture, or full bench report; retained unchanged at absolute_path"
            if excluded else None
        )
        if not excluded:
            selected.append(name)
    for name in selected:
        subprocess.run(
            ["scp", HOST + ":" + REMOTE + "/" + name, str(destination / name)],
            check=True, capture_output=True,
        )
    check = subprocess.run(
        ["ssh", HOST, "cd " + shlex.quote(REMOTE) + " && sha256sum -c SHA256SUMS"],
        capture_output=True, text=True,
    )
    after = snapshot()
    if before != after:
        raise SystemExit("Original inventory changed during collection")
    for row in rows:
        if row["local_path"]:
            data = (ROOT / row["local_path"]).read_bytes()
            if len(data) != row["size_bytes"] or hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise SystemExit("Copied bytes differ: " + row["relative_path"])
    receipt = {
        "host": HOST, "remote_root": REMOTE,
        "regular_file_count": len(rows),
        "original_bytes": sum(row["size_bytes"] for row in rows),
        "before_after_all_original_hashes_equal": True,
        "snapshot_sha256": hashlib.sha256(before.encode()).hexdigest(),
        "copied_files": len(selected), "excluded_files": len(rows) - len(selected),
        "original_manifest_command": "sha256sum -c SHA256SUMS",
        "original_manifest_exit": check.returncode,
        "original_manifest_stdout": check.stdout,
        "original_manifest_stderr": check.stderr,
        "original_manifest_unlisted": sorted(
            set(row["relative_path"] for row in rows)
            - {line.split("  ", 1)[1] for line in (destination / "SHA256SUMS").read_text().splitlines()}
        ),
        "files": rows,
    }
    (ROOT / "source-inventory.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: value for key, value in receipt.items() if key != "files"}, indent=2))


if __name__ == "__main__":
    main()
