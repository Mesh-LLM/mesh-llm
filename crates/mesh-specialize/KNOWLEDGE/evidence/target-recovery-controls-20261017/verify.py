# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
# How to run: python3 verify.py
import hashlib
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent
    entries = [line.split("  ", 1) for line in (root / "SHA256SUMS").read_text().splitlines()]
    expected = {name for _, name in entries}
    actual = {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}
    if actual != expected | {"SHA256SUMS"} or len(entries) != len(expected):
        raise SystemExit("FAIL: file inventory differs")
    for digest, name in entries:
        path = root / name
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise SystemExit(f"FAIL: unsafe path {name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"FAIL: SHA-256 {name}")
    inventory = (root / "inventory.tsv").read_text().splitlines()
    inventoried: set[str] = set()
    for line in inventory[1:]:
        digest, size, name = line.split("\t")
        path = root / name
        if path.stat().st_size != int(size) or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"FAIL: hash/bytes {name}")
        inventoried.add(name)
    if inventoried != actual - {"SHA256SUMS", "inventory.tsv"}:
        raise SystemExit("FAIL: byte inventory coverage")
    total = sum((root / name).stat().st_size for name in actual)
    if total > 1_000_000:
        raise SystemExit(f"FAIL: package exceeds 1 MB: {total}")
    print(f"PASS: {len(actual)} files, {total} bytes, all hashes and byte counts verified")


if __name__ == "__main__":
    main()
