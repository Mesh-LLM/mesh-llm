#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Verify the frozen package without executing its archived scripts."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--sources", action="store_true", help="Also compare current repository source hashes")
    arguments = parser.parse_args()
    directory: Path = arguments.directory.resolve()
    failures: list[str] = []
    expected: set[str] = {"MANIFEST.tsv"}
    total = 0
    for line in (directory / "MANIFEST.tsv").read_text().splitlines():
        digest, size_text, name = line.split("\t", 2)
        path = directory / name
        expected.add(name)
        if not path.resolve().is_relative_to(directory) or path.is_symlink():
            failures.append(f"Unsafe path: {name}")
            continue
        if not path.is_file():
            failures.append(f"Missing: {name}")
            continue
        payload = path.read_bytes()
        total += len(payload)
        if len(payload) != int(size_text) or hashlib.sha256(payload).hexdigest() != digest:
            failures.append(f"Mismatch: {name}")
    actual = {str(path.relative_to(directory)) for path in directory.rglob("*") if path.is_file()}
    failures.extend(f"Unexpected: {name}" for name in sorted(actual - expected))
    total += (directory / "MANIFEST.tsv").stat().st_size
    if total > 2_500_000:
        failures.append(f"Size limit exceeded: {total}")
    before = (directory / "source-before.sha256").read_bytes()
    if before != (directory / "source-after.sha256").read_bytes():
        failures.append("Source before/after inventories differ")
    if arguments.sources:
        repository = directory.parents[4]
        for line in before.decode().splitlines():
            digest, name = line.split("  ", 1)
            path = repository / name
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                failures.append(f"Source mismatch: {name}")
    for failure in failures:
        print(f"FAIL {failure}")
    if failures:
        return 1
    print(f"PASS {len(expected) - 1} manifest entries; {total} bytes including manifest; limit 2500000")
    print(f"PASS source before/after inventories identical; repository comparison={arguments.sources}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
