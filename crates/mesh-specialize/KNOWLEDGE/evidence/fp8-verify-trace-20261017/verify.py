# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
# How to run: python3 verify.py [package-directory]
"""Verify local receipts only; never contact the GPU host or run the analyzer."""

import hashlib
import json
from pathlib import Path
import sys


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    inventory = json.loads((root / "package-inventory.json").read_text())
    expected = {row["path"] for row in inventory}
    actual = {str(path.relative_to(root)) for path in root.rglob("*") if path.is_file()}
    assert actual == expected | {"package-inventory.json"}, "Unlisted or missing files"
    for row in inventory:
        data = (root / row["path"]).read_bytes()
        assert len(data) == row["size_bytes"], row["path"]
        assert hashlib.sha256(data).hexdigest() == row["sha256"], row["path"]
    source = json.loads((root / "source-inventory.json").read_text())
    assert source["regular_file_count"] == len(source["files"]) == 58
    assert source["original_bytes"] == sum(row["size_bytes"] for row in source["files"])
    assert source["before_after_all_original_hashes_equal"] is True
    assert source["original_manifest_exit"] == 0
    assert source["copied_files"] == 50 and source["excluded_files"] == 8
    for row in source["files"]:
        assert row["absolute_path"] == source["remote_root"] + "/" + row["relative_path"]
        if row["local_path"]:
            data = (root / row["local_path"]).read_bytes()
            assert len(data) == row["size_bytes"], row["relative_path"]
            assert hashlib.sha256(data).hexdigest() == row["sha256"], row["relative_path"]
        else:
            assert row["exclusion_reason"]
    attribution = json.loads((root / "originals/attribution.json").read_text())
    for kv, rounds in (("bf16", 65), ("fp8", 67)):
        summary = attribution[kv]
        windows = json.loads((root / f"originals/{kv}-replay-windows.json").read_text())
        assert summary["rounds"] == summary["window_proof"]["measured_graphs"] == len(windows) == rounds
        assert len({row["correlationId"] for row in windows}) == rounds
        assert len(summary["window_proof"]["excluded_warmup_graphs"]) == 2
        assert summary["completed_output_tokens"] == 256
        partial = next(row for row in summary["attention_kernels"] if "fine_" in row["kernel"])
        assert partial["occurrences"] == rounds * 16
        print(f"{kv}: {rounds} rounds; attention partial {partial['gpu_ms'] / rounds:.9f} ms/round")
    comparisons = attribution["archive_comparison"]
    assert len(comparisons) == 14
    assert all(row["tokens_equal"] and row["acceptance_equal"] and row["cursor_equal"] for row in comparisons)
    assert json.loads((root / "originals/task-exit.json").read_text())["exit_code"] == 0
    assert json.loads((root / "originals/final-receipt.json").read_text())["owned_groups_remaining"] == 0
    total = sum(path.stat().st_size for path in root.rglob("*") if path.is_file())
    assert total <= 1_000_000, total
    print(f"PASS: {len(actual)} files, {total} bytes; 58 originals inventoried; 14 archived comparisons")


if __name__ == "__main__":
    main()
