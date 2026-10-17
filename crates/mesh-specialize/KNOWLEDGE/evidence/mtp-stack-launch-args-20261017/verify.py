# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
# How to run: python3 -B verify.py
"""Verify static evidence integrity without executing archived analyzers."""

import hashlib
import sys
from pathlib import Path


def main() -> int:
    """Check the exact file roster, sizes, SHA256 hashes, and 2 MB ceiling."""
    root = Path(__file__).resolve().parent
    expected: set[str] = {"MANIFEST.tsv"}
    errors: list[str] = []
    for line in (root / "MANIFEST.tsv").read_text().splitlines():
        digest, size, name = line.split("\t")
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or name in expected:
            errors.append(f"invalid/duplicate manifest path: {name}")
            continue
        expected.add(name)
        path = root / relative
        if not path.is_file() or path.is_symlink():
            errors.append(f"missing/nonregular: {name}")
            continue
        if path.stat().st_size != int(size):
            errors.append(f"size mismatch: {name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            errors.append(f"hash mismatch: {name}")
    paths = list(root.rglob("*"))
    actual = {path.relative_to(root).as_posix() for path in paths if path.is_file() or path.is_symlink()}
    errors.extend(f"unexpected: {name}" for name in sorted(actual - expected))
    errors.extend(f"symlink: {path.relative_to(root)}" for path in paths if path.is_symlink())
    total = sum(path.stat().st_size for path in paths if path.is_file())
    if total > 2_000_000:
        errors.append(f"budget exceeded: {total}")
    for error in errors:
        print(error, file=sys.stderr)
    if errors:
        return 1
    print(f"PASS: {len(actual)} files, {total} logical bytes; exact roster, sizes and SHA256")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
