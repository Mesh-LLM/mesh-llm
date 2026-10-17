import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def main():
    manifest = json.loads((ROOT / "REMOTE-MANIFEST.json").read_text())
    copied = [row for row in manifest["files"] if row["local_path"]]
    excluded = [row for row in manifest["files"] if not row["local_path"]]
    for row in copied:
        data = (ROOT / row["local_path"]).read_bytes()
        assert len(data) == row["bytes"], row["local_path"]
        assert hashlib.sha256(data).hexdigest() == row["sha256"], row["local_path"]
    qa = ROOT / "remote/qa-a"
    comparisons = json.loads((qa / "comparison.json").read_text())["cases"]
    assert len(comparisons) == 106
    assert sum(case["rc"] == 0 for case in comparisons) == 104
    assert sum(case["rc"] == 1 for case in comparisons) == 2
    receipts = [json.loads(p.read_text()) for p in (qa / "checks").glob("*.json")]
    assert len(receipts) == 53
    assert sum(not receipt["invalid_probe"] for receipt in receipts) == 52
    postcheck = json.loads((ROOT / "remote/qa-a-postcheck.json").read_text())
    assert postcheck["status"] == "PASS"
    assert postcheck["checked_successful_invocations"] == 104
    assert postcheck["invalid_probes"] == 2
    build = json.loads((ROOT / "remote/result.json").read_text())
    assert build["verdict"] == "FAIL"
    assert build["exit_codes"]["clippy"] == 101
    assert build["exit_codes"]["baseline-clippy"] == 101
    assert build["clippy_matches_untouched_baseline"] is True
    files = sorted(p for p in ROOT.rglob("*") if p.is_file())
    total = sum(p.stat().st_size for p in files)
    assert total <= 2_000_000, total
    checksums = ROOT / "PACKAGE-SHA256SUMS"
    if checksums.exists():
        entries = checksums.read_text().splitlines()
        assert len(entries) == len(files) - 1
        for entry in entries:
            digest, relative = entry.split("  ", 1)
            assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == digest, relative
    print(json.dumps({"status": "PASS", "local_files": len(files), "local_bytes": total,
        "copied_remote_files": len(copied), "copied_remote_bytes": sum(row["bytes"] for row in copied),
        "excluded_remote_files": len(excluded), "excluded_remote_bytes": sum(row["bytes"] for row in excluded),
        "remote_manifest_entries": len(manifest["files"])}))


if __name__ == "__main__":
    main()
