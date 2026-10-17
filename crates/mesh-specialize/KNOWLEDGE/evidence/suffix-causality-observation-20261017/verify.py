# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
# How to run: python3 -B verify.py [PACKAGE]. No remote access or archived execution.
"""Check package integrity and retained diagnostic contracts, not omitted arrays."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import re
import sys


def require(condition: bool, label: str) -> None:
    if not condition:
        raise SystemExit("FAIL: " + label)


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            hasher.update(block)
    return hasher.hexdigest()


def verify(root: Path) -> None:
    rows = [line.split("\t") for line in (root / "MANIFEST.tsv").read_text().splitlines()]
    expected = {name for _, _, name in rows}
    files = [path for path in root.rglob("*") if path.is_file()]
    require(not any(path.is_symlink() for path in root.rglob("*")), "symlink")
    require(len(rows) == len(expected), "duplicate member")
    require({str(path.relative_to(root)) for path in files} == expected | {"MANIFEST.tsv"}, "exact membership")
    for sha, size, name in rows:
        require(not Path(name).is_absolute() and ".." not in Path(name).parts, "safe member")
        path = root / name
        require(path.stat().st_size == int(size) and digest(path) == sha, name)
    total = sum(path.stat().st_size for path in files)
    require(total <= 2000000, "package budget")
    require(len((root / "README.md").read_text().splitlines()) <= 40, "README budget")
    inventory = json.loads((root / "inventory.json").read_bytes())
    entries = inventory["entries"]
    remotes = {entry["remote"]: entry for entry in entries}
    require(len(entries) == len(remotes), "unique remote inventory")
    for entry in entries:
        require(Path(entry["remote"]).is_absolute() and bool(entry["reason"]), "remote path/reason")
        require(entry["bytes"] >= 0 and re.fullmatch("[0-9a-f]{64}", entry["sha256"]) is not None, "remote hash/size")
        if entry["local"]:
            path = root / entry["local"]
            require(str(path.relative_to(root)) in expected, "inventoried member")
            require(path.stat().st_size == entry["bytes"] and digest(path) == entry["sha256"], "exact original copy")
    before = json.loads((root / "remote-before.json").read_bytes())
    after = json.loads((root / "remote-after.json").read_bytes())
    require(before == after, "collection remote preservation")
    require(before["entries"] == [{key: entry[key] for key in ["remote", "bytes", "sha256"]} for entry in entries], "raw inventory binding")
    preservation = before["preservation"]
    require(all(preservation[key] for key in ["before_after_equal", "final_hashes_equal", "final_passed", "local_before_after_equal"])
            and preservation["files"] == 25016, "original preservation equality")
    raw = remotes[inventory["roots"]["R"] + "/depth1-off.json"]
    require(raw["bytes"] == 109867547 and raw["sha256"] == "91228d5d9dcd3c9ed6ff97bb18bb8721775ffccad2314c5fcafbe08338b8ea8b" and raw["local"] is None, "full remote report")
    load = lambda name: json.loads((root / "originals/R" / name).read_bytes())
    final = load("final-adjudication.json")
    initial = load("independent-observation.json")
    require(final["initial_checker_exit"] == 2 and initial["status"] == "INVALID" and load("observation-check-exit.json")["rc"] == 2, "initial INVALID preserved")
    require(final["observation_exit"] == 0 and final["status"] == "PASS" and final["gpu_invocations"] == 1, "separate CPU adjudication")
    require(final["workload_exit"]["rc"] == final["strict_checker_exit"]["rc"] == 1
            and load("strict-check.json")["passed"] is False, "strict FAIL retained")
    require(load("orchestration-exit.json")["rc"] == 0, "orchestration receipt")
    differences = load("exact-prior-differences.json")
    require(differences == final["exact_differences"] and [row["path"] for row in differences] ==
            ["/model_source/startup_verification_seconds", "/request/ptx_path"], "only two allowed metadata differences")
    strict = load("full-strict-comparisons.json")
    require(strict["full_cases_equal"] and strict["original_cases"] == strict["current_cases"]
            and strict["full_prior_report_equal_except_new_suffix"] is False, "unchanged strict cases, initial comparison failure")
    require(len(initial["raw_arrays"]) == 52 and len(initial["comparisons"]) == 32, "remote decoded accounting")
    require(all(row["equal"] and row["mismatched_words"] == 0 for row in initial["comparisons"].values()), "retained precise comparisons")
    require(all(row["nonfinite"] == 0 for row in initial["raw_arrays"].values()), "retained finiteness receipts")
    for side in ["G", "W"]:
        closure = final[side + "_closure"]
        require(closure["status"] == "PASS" and closure["ordinary_partition_equal"] and closure["record_equal"]
                and closure["fold_prefix_equal"] == [True, True], "same-M2 closure")
    require(final["prefix_status"] == "PASS" and final["stage"] == "fixed-fixture-prefix-invariance", "prefix invariance receipt")
    endpoints = json.loads(gzip.decompress((root / "derived-endpoints.json.gz").read_bytes()))
    require(endpoints["G_tokens"] == [760, 9662] and endpoints["W_verify_input_depth1_accepted0"] == [760, 9663], "actual G/W inputs")
    require(endpoints["W_unrecorded_endpoint"] == endpoints["W_recorded_endpoint"] == endpoints["W_paused_endpoint"], "W endpoint reports")
    require(endpoints["W_endpoint_guards"] == [True, True] and len(endpoints["G_endpoints"]) == 4, "endpoint guards")
    invocation, frozen = load("depth1-off.invocation.json"), load("frozen-invocation.json")
    argv = list(frozen["argv"])
    for index in [0, 10, 14]:
        argv[index] = invocation["argv"][index]
    require(argv == invocation["argv"] and invocation["env"] == frozen["env"] and invocation["cwd"] == frozen["cwd"], "frozen argv/env/cwd")
    require(load("prompt.json") == list(map(int, invocation["argv"][6].split(","))), "prompt binding")
    for name, sha in load("source-bindings.json").items():
        require(digest(root / "sources" / name) == sha, "bound source")
    for name, sha in load("artifact-bindings.json").items():
        require(remotes[name]["sha256"] == sha, "artifact binding")
    names = set()
    for path in (root / "originals/B").glob("*.log"):
        names.update(re.findall(r"^test (\S+) \.\.\. ok$", path.read_text(), re.MULTILINE))
    require(len(names) == 47, "47 unique source-bound Linux selected tests")
    for name in ["all-target-check", "baseline-all-target-check", "strict-clippy", "baseline-strict-clippy"]:
        require((root / "originals/B" / (name + ".exit")).read_text().strip() == "101", "failed check/Clippy")
    for name in ["all-target-check", "strict-clippy"]:
        require((root / "originals/B" / ("candidate-" + name + ".full-diagnostics")).read_bytes() ==
                (root / "originals/B" / ("baseline-" + name + ".full-diagnostics")).read_bytes(), "fresh baseline matching failures")
    cleanup = load("cleanup.json")
    require(cleanup["exact_states_restored"] and cleanup["owned_groups_reaped_before_restore"] and cleanup["health200"], "lifecycle")
    require(inventory["independent_review"] == "APPROVED diagnostic-only scope; bg_206069d3; no blockers" and inventory["raw_arrays_recomputed_locally"] is False, "bounded review and local limits")
    print(json.dumps({"status": "PASS", "files": len(files), "bytes": total, "unique_linux_tests": 47,
                       "raw_arrays_recomputed_locally": False, "independent_review": inventory["independent_review"]}))


if __name__ == "__main__":
    verify(Path(sys.argv[1]) if len(sys.argv) == 2 else Path(__file__).resolve().parent)
