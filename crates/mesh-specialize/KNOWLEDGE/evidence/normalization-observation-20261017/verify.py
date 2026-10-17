#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# How to run: python3 -B verify.py [PACKAGE] [FULL_REPORT]
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import struct
import sys

from extract import REPORT_SHA, extract


@dataclass(frozen=True, slots=True)
class VerificationError(Exception):
    detail: str

    def __str__(self) -> str:
        return self.detail


def require(condition: bool, detail: str) -> None:
    if not condition:
        raise VerificationError(detail)


def verify(root: Path) -> int:
    lines = (root / "MANIFEST.tsv").read_text().splitlines()
    expected = {"MANIFEST.tsv"}
    total = (root / "MANIFEST.tsv").stat().st_size
    for line in lines:
        digest, size, name = line.split("\t")
        require(name not in expected and not Path(name).is_absolute() and ".." not in Path(name).parts, "manifest path")
        expected.add(name)
        path = root / name
        require(path.is_file() and not path.is_symlink(), "missing or symlink: " + name)
        raw = path.read_bytes()
        require(len(raw) == int(size) and hashlib.sha256(raw).hexdigest() == digest, "integrity: " + name)
        total += len(raw)
    actual = {str(path.relative_to(root)) for path in root.rglob("*") if not path.is_dir()}
    require(actual == expected, "extra or missing files")
    require(not any(path.is_symlink() for path in root.rglob("*")), "symlink")
    require(total <= 2000000, "package exceeds 2MB")
    inventory = json.loads((root / "inventory.json").read_text())
    require(inventory["strict_recovery"] == "FAIL" and inventory["independent_review"] == "APPROVED", "unsupported promotion")
    require((root / "remote-before.json").read_bytes() == (root / "remote-after.json").read_bytes(), "remote originals changed")
    require(inventory["remote_top_level_files"] == json.loads((root / "remote-before.json").read_text()), "inventory provenance")
    for item in inventory["remote_top_level_files"]:
        if item["retained"]:
            path = root / "originals" / item["origin"] / Path(item["path"]).name
            raw = path.read_bytes()
            require(len(raw) == item["bytes"] and hashlib.sha256(raw).hexdigest() == item["sha256"], "original copy mismatch")
    for name, digest in json.loads((root / "originals/R/source-bindings.json").read_text()).items():
        require(hashlib.sha256((root / "sources" / name).read_bytes()).hexdigest() == digest, "historical source mismatch")
    summary = json.loads((root / "originals/R/final-summary.json").read_text())
    require(summary["workload"]["rc"] == summary["strict"]["rc"] == 1, "strict exit relabeled")
    require(summary["workload"]["status"] == summary["strict"]["status"] == "FAIL", "strict success relabeled")
    require(summary["observation"]["rc"] == summary["orchestration"]["rc"] == 0, "observation exits")
    data = json.loads((root / "derived-normalization.json").read_text())
    require(data["full_report_sha256"] == REPORT_SHA and data["full_report_bytes"] == 56152668, "derived provenance")
    require(data["all_passed"] is False and data["native_mtp_admitted"] is False, "strict failure relabeled")
    require(len(data["cases"]) == 2 and all(case["passed"] is False for case in data["cases"]), "strict cases relabeled")
    comparisons = json.loads((root / "originals/R/full-strict-comparisons.json").read_text())
    require(len(comparisons) == 3, "three baseline comparisons")
    for prior in comparisons.values():
        require(prior["full_cases_equal"] is True and prior["original_cases"] == prior["current_cases"] == data["cases"], "strict baseline changed")
    nested = data["normalization_observation"]
    require(nested["status"] == "complete" and nested["report"]["status"] == "valid_observation", "invalid normalization")
    observed = nested["report"]
    require(len(observed["endpoints"]) == 4, "four endpoints")
    for endpoint, rows in zip(observed["endpoints"], (1, 1, 2, 2)):
        require(endpoint["equal"] is True, "endpoint unequal")
        require(endpoint["cursor"] == {"equal": True, "left": 106, "right": 106}, "endpoint cursor")
        require(endpoint["poison"] == {"equal": True, "left": False, "right": False}, "endpoint poison")
        for field, extent in (("hidden", rows * 10240), ("history", 61440), ("recurrent", 3145728)):
            result = endpoint[field]
            require(result["equal_bits"] is True and result["left"] == result["right"] and result["left"]["bytes"] == extent, "endpoint digest")
            require(all(result[key] == 0 for key in ("mismatched_bytes", "mismatched_words", "nonfinite_pairs", "finite_max_abs", "finite_max_relative")), "endpoint statistics")
    arrays: dict[str, bytes] = {}
    for name, rows in (("A", 1), ("A2", 1), ("B", 2), ("R", 2)):
        capture = observed["captures"][name]
        require(capture["shape"] == [rows, 5120], "capture shape")
        for field in ("carried_input", "normalized"):
            record = capture[field]
            raw = bytes.fromhex(record["little_endian_hex"])
            require(len(raw) == rows * 10240 and raw == struct.pack("<" + "H" * rows * 5120, *record["bf16_bits"]), "capture encoding")
            require(record["digest"] == {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}, "capture digest")
            require(all(word & 0x7f80 != 0x7f80 for word in record["bf16_bits"]), "nonfinite capture")
            arrays[name + "." + field] = raw
    require(len(observed["comparisons"]) == 4, "eight field comparisons")
    for label, left, right, left_row, right_row in (
        ("A_B_row0", "A", "B", 0, 0), ("B_R_row0", "B", "R", 0, 0),
        ("B_R_row1", "B", "R", 1, 1), ("A2_B_row1", "A2", "B", 0, 1),
    ):
        pair = observed["comparisons"][label]
        require(pair["rows"] == [left_row, right_row], "row pairing")
        for field in ("carried_input", "normalized"):
            left_bytes = arrays[left + "." + field][left_row * 10240:(left_row + 1) * 10240]
            right_bytes = arrays[right + "." + field][right_row * 10240:(right_row + 1) * 10240]
            result = pair[field]
            require(left_bytes == right_bytes and result["equal_bits"] is True, "normalized equality")
            require(result["left"] == result["right"] == {"bytes": 10240, "sha256": hashlib.sha256(left_bytes).hexdigest()}, "comparison digest")
            require(all(result[key] == 0 for key in ("mismatched_bytes", "mismatched_words", "nonfinite_pairs", "finite_max_abs", "finite_max_relative")), "comparison statistics")
    tests = (root / "originals/B/unique-tests.txt").read_text().splitlines()
    require(len(set(tests)) == len(tests) == 40 and all(line.endswith(" ... ok") for line in tests), "Linux40 receipt")
    for name in ("all-target-check", "baseline-all-target-check", "strict-clippy", "baseline-strict-clippy"):
        require((root / "originals/B" / (name + ".exit")).read_text().strip() == "101", "baseline failure relabeled")
    return total


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    try:
        total = verify(root)
        print(f"Local package integrity PASS: {total} bytes; eight retained arrays and eight comparisons checked; strict recovery FAIL; review APPROVED")
        if len(sys.argv) > 2:
            require(extract(Path(sys.argv[2])) == (root / "derived-normalization.json").read_bytes(), "full report extraction mismatch")
            print("Pinned full report extraction PASS")
        else:
            print("Omitted remote full report/recurrence arrays NOT recomputed; use FULL_REPORT argument for extraction verification")
        return 0
    except (VerificationError, OSError, ValueError, KeyError, TypeError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
