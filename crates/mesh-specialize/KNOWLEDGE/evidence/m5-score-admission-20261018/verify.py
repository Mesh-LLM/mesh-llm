# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
# How to run: python3 -B verify.py [PACKAGE_DIRECTORY]
from __future__ import annotations

import gzip
import json
from pathlib import Path, PurePosixPath
import re
import stat
import sys

sys.dont_write_bytecode = True
from admission import check_lifecycle, check_scores, digest, load, require


def safe(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    require(bool(name) and not path.is_absolute() and ".." not in path.parts
            and str(path) == name and "\\" not in name, "unsafe package path")
    return path


def check_files(root: Path) -> None:
    require(not root.is_symlink() and root.is_dir(), "package root")
    package = load(root / "package.json")
    require(package["schema"] == 1 and package["review_status"] == "BLOCKED_CLEANUP_PROOF", "review metadata")
    require(package["scope"] == "ADMISSION_ONLY", "package scope")
    require(package.get("admission_verified") is True, "admission verification metadata")
    require(package.get("lifecycle_order_verified") is False, "cleanup ordering unverified")
    require(package.get("cross_engine_qualified") is False, "cross-engine unqualified")
    require(package.get("campaign_status") == "BLOCKED", "campaign blocked")
    review = load(root / "review.json")
    require(review.get("reviewer") == "GENERAL"
            and review.get("task_id") == "bg_af15e2e7"
            and review.get("session_id") == "ses_eb22ae7aeffe0kRU7Q6itiLuAz", "independent review identity")
    require(review.get("status") == "BLOCKED_CLEANUP_PROOF"
            and review.get("admission_verified") is True
            and review.get("lifecycle_order_verified") is False
            and bool(review.get("blocker")), "independent review blocked")
    entries = package["files"]
    require(len(entries) == len({entry["path"] for entry in entries}), "duplicate membership")
    expected = {str(safe(entry["path"])) for entry in entries} | {"package.json"}
    expected_dirs = {"."}
    for name in expected:
        expected_dirs.update(str(parent) for parent in PurePosixPath(name).parents)
    actual, directories, total = set(), {"."}, 0
    require(stat.S_IMODE(root.stat().st_mode) == 0o555, "root permission mode")
    for path in root.rglob("*"):
        require(not path.is_symlink(), "symlink")
        relative = str(path.relative_to(root))
        mode = path.stat().st_mode
        require(stat.S_ISDIR(mode) or stat.S_ISREG(mode), "special file")
        if path.is_dir():
            directories.add(relative)
            require(stat.S_IMODE(mode) == 0o555, "directory permission mode")
        else:
            actual.add(relative)
            total += path.stat().st_size
            require(stat.S_IMODE(mode) == 0o444, "file permission mode")
    require(actual == expected and directories == expected_dirs, "exact membership")
    require(total <= 2_000_000, "package budget")
    for entry in entries:
        data = (root / entry["path"]).read_bytes()
        require(len(data) == entry["bytes"] and digest(data) == entry["sha256"], "package hash/bytes")


def check_bindings(root: Path) -> None:
    bindings = load(root / "bindings.json")
    before = json.loads(gzip.decompress((root / "inventory.before.json.gz").read_bytes()))
    after = json.loads(gzip.decompress((root / "inventory.after.json.gz").read_bytes()))
    require(before == after, "actual before/after preservation")
    require(before["local_head"] == "09c6a42830824aaef916f311358a78a7ed42370c", "current HEAD provenance")
    expected = {item["path"]: item for category in ("originals", "sources", "inputs", "provenance", "excluded")
                for item in before[category]}
    require(len(bindings) == len({entry["path"] for entry in bindings}), "duplicate original bindings")
    preserved = {}
    for entry in bindings:
        stored = str(safe(entry["stored"]))
        require(entry["path"] in expected and Path(entry["path"]).is_absolute(), "original path binding")
        require({key: entry[key] for key in ("path", "sha256", "bytes")} == expected[entry["path"]], "original binding hash/bytes")
        data = (root / stored).read_bytes()
        require(type(entry["gzip"]) is bool, "compression flag")
        if entry["gzip"]:
            data = gzip.decompress(data)
        require(len(data) == entry["bytes"] and digest(data) == entry["sha256"], "decompressed original hash/bytes")
        preserved[entry["path"]] = data
    remote = "/home/ndizazzo/dev/mesh/worktrees/m5-admission-20261018.0v2KtJ/"
    originals = {entry["path"] for entry in before["originals"]}
    require(originals.issubset(preserved) and len(originals) == 74, "all original files preserved")
    receipt = preserved[remote + "receipts.sha256"]
    require(digest(receipt) == next(entry["sha256"] for entry in before["originals"]
            if entry["path"] == remote + "receipts.sha256"), "original receipt manifest binding")
    receipt_paths = set()
    for line in receipt.decode().splitlines():
        hash_value, relative = line.split("  ", 1)
        safe(relative)
        require(relative not in receipt_paths and re.fullmatch("[0-9a-f]{64}", hash_value) is not None, "receipt entry")
        receipt_paths.add(relative)
        require(digest(preserved[remote + relative]) == hash_value, "original receipt hash")
    require({remote + name for name in receipt_paths} == originals - {remote + "receipts.sha256"}, "original receipt membership")
    source_maps = [preserved[remote + "source." + name + ".json"]
                   for name in ("before", "after", "expected", "local.final")]
    require(all(len(data) == 125545 and data == source_maps[0] for data in source_maps), "four source maps lossless equality")
    source_map = json.loads(source_maps[0])
    require(len(source_map) == len(before["sources"]) == len(before["local_sources"]) == 898, "898 maintained sources")
    prefix = "/home/ndizazzo/dev/mesh/worktrees/n5-verify-recovery-20261018.1OOgEk/src/"
    for entry, local in zip(before["sources"], before["local_sources"], strict=True):
        relative = entry["path"].removeprefix(prefix)
        safe(relative)
        require(entry["sha256"] == source_map[relative] == local["sha256"]
                and entry["bytes"] == local["bytes"] and local["path"].endswith("/" + relative), "source/current HEAD equality")
    inputs = load(root / "originals/inputs.before.json")
    require({entry["path"]: entry["sha256"] for entry in before["inputs"]} == inputs, "actual input hashes")
    excluded = load(root / "excluded-originals.json")
    require(len(excluded) == len({entry["path"] for entry in excluded}), "duplicate exclusions")
    require({entry["path"] for entry in excluded} == set(expected) - set(preserved), "complete exclusions")
    for entry in excluded:
        require({key: entry[key] for key in ("path", "sha256", "bytes")} == expected[entry["path"]]
                and bool(entry["reason"]), "excluded path/hash/bytes/reason")
    require(load(root / "originals/slice.binding.json")["original_sha256"] in inputs.values(), "original corpus binding")


def verify(root: Path) -> None:
    check_files(root)
    check_bindings(root)
    check_scores(root, "baseline")
    check_scores(root, "candidate")
    check_lifecycle(root)


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) == 2 else Path(__file__).resolve().parent
    require(len(sys.argv) <= 2, "usage: python3 -B verify.py [PACKAGE_DIRECTORY]")
    verify(root)
    print("PASS: admission archive checks; 2 raw files, 511 records/267764 bytes each; "
          "admission_verified=true; lifecycle_order_verified=false; review BLOCKED_CLEANUP_PROOF")


if __name__ == "__main__":
    main()
