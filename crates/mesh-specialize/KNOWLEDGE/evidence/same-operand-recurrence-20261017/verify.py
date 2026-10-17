# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# How to run: /opt/homebrew/bin/python3 -B verify.py [PACKAGE]
"""Verify this bounded receipt package without executing original evidence code."""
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
    inventory = json.loads((root / "inventory.json").read_bytes())
    rows = [line.split("\t") for line in (root / "package.tsv").read_text().splitlines()]
    expected = {row[2] for row in rows}
    require(len(rows) == len(expected), "duplicate seal member")
    actual = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
    require(actual == expected | {"package.tsv"}, "exact local membership")
    require(not any(p.is_symlink() for p in root.rglob("*")), "symlink")
    for sha256, size, name in rows:
        require(not Path(name).is_absolute() and ".." not in Path(name).parts, "safe member")
        path = root / name
        require(path.stat().st_size == int(size) and digest(path) == sha256, name)
    total = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    require(total <= 2000000, "logical byte budget")
    require(len((root / "README.md").read_text().splitlines()) <= 40, "README line budget")
    remotes = {entry["remote"]: entry for entry in inventory["entries"]}
    require(len(remotes) == len(inventory["entries"]), "duplicate remote")
    for entry in remotes.values():
        require(Path(entry["remote"]).is_absolute(), "absolute remote")
        require(entry["bytes"] >= 0 and re.fullmatch("[0-9a-f]{64}", entry["sha256"]) is not None,
                "complete raw size/hash")
        require(bool(entry["reason"]), "exclusion/copy reason")
        if entry["local"]:
            path = root / entry["local"]
            require(path.stat().st_size == entry["bytes"] and digest(path) == entry["sha256"],
                    "unchanged original " + entry["local"])
    report = remotes[inventory["roots"]["R"] + "/depth1-off.json"]
    require(report["bytes"] == 54350651 and report["sha256"] ==
            "fe173c56746b4246eaf3ce99638eb8a8b46ec3dece90393e99939006f507610e", "raw report binding")
    require(report["local"] is None and inventory["report_gzip_bytes"] == 28581118,
            "full report excluded, not substituted")
    for path in root.rglob("*.gz"):
        original = remotes[next(entry["remote"] for entry in remotes.values()
                                if entry["local"] == str(path.relative_to(root)))]
        with gzip.open(path, "rb") as stream:
            raw = stream.read()
        require(len(raw) == original["bytes"] and hashlib.sha256(raw).hexdigest() == original["sha256"],
                "lossless gzip raw binding")
    require(digest(root / "originals/R/receipt.sha256") ==
            "3c519b59a6ae01d67cf70ed10b38df7328ed8668afee1d1950cd8d7a2b58dfcf", "original manifest")
    for source, sha256 in json.loads((root / "originals/R/source-bindings.json").read_bytes()).items():
        require(digest(root / "sources" / source) == sha256, "bound diagnostic source " + source)
    require((root / "originals/R/preservation-before.json").read_bytes() ==
            (root / "originals/R/preservation-after.json").read_bytes(), "preservation equality")
    summary = json.loads((root / "originals/R/final-summary.json").read_bytes())
    require([summary[key]["rc"] for key in
             ["workload", "strict_checker", "observation_checker", "orchestration"]] == [1, 1, 0, 0],
            "strict vs diagnostic vs orchestration exits")
    require(summary["invocations"] == 1 and summary["diagnostic"] == {"status": "PASS", "errors": []},
            "single diagnostic")
    require(summary["preservation"]["passed"] and summary["cleanup"]["exact_states_restored"]
            and summary["cleanup"]["owned_groups_reaped_before_restore"] and summary["health"]["status"] == "200",
            "lifecycle receipts")
    observation = json.loads((root / "originals/R/independent-observation.json").read_bytes())
    arrays = observation["raw_array_checks"]
    require(len(arrays) == 26 and sum(row["bytes"] for row in arrays.values()) == 25793088,
            "parent decoded array accounting")
    require(observation["native_mtp_admitted"] is False and observation["source_bound_checks"],
            "admission closed and source-bound limits")
    require(observation["classification"] == {"ordinary_partition_equal": True, "record_equal": True,
                                              "fold_prefix_equal": [True, True]}, "parent classifications")
    require(all(row["equal_bits"] and row["mismatched_bytes"] == 0
                for row in observation["comparisons"].values()), "parent bitwise comparisons")
    strict = json.loads((root / "originals/R/strict-check.json").read_bytes())
    require(strict["passed"] is False and strict["errors"] and strict["native_mtp_admitted"] is False,
            "strict failure retained")
    comparisons = json.loads((root / "originals/R/full-strict-comparisons.json").read_bytes())
    for pair in comparisons.values():
        require(pair["full_cases_equal"] and pair["prior_cases"] == pair["current_cases"], "prior strict cases")
        require(any(case["passed"] is False for case in pair["prior_cases"]), "prior failed gates")
    invocation = json.loads((root / "originals/R/depth1-off.invocation.json").read_bytes())
    frozen = json.loads((root / "originals/R/frozen-invocation.json").read_bytes())
    argv = list(frozen["argv"])
    for index in [0, 10, 14]:
        argv[index] = invocation["argv"][index]
    require(argv == invocation["argv"] and invocation["env"] == frozen["env"]
            and invocation["cwd"] == frozen["cwd"], "frozen invocation")
    inputs = json.loads((root / "originals/R/input-bindings.json").read_bytes())
    require(inputs["token_count"] == 106 and inputs["derived_capacity"] == 108
            and inputs["reported_token_ids_match"], "input fixture")
    require(digest(root / "originals/R/prompt.json") == inputs["prompt_file_sha256"] and
            digest(root / "originals/R/depth1-off.invocation.json") == inputs["invocation_sha256"], "input hashes")
    artifacts = json.loads((root / "originals/R/artifact-bindings.json").read_bytes())
    for path, sha256 in artifacts.items():
        require(remotes[path]["sha256"] == sha256, "binary/model/PTX actual binding")
    logs = ["same-boundary", "same-fixture", "operands", "comparison", "cuda-checker",
            "public-checker", "xtask-stream-verify", "boundary-exact-retry", "fixture-exact-retry"]
    names = set()
    executions = 0
    for name in logs:
        text = (root / ("originals/B/" + name + ".log")).read_text()
        tests = re.findall(r"^test (\S+) \.\.\. ok$", text, re.MULTILINE)
        names.update(tests)
        executions += len(tests)
    require(len(names) == 35 and executions == 50, "actual Linux test identities/counts")
    for name in ["same-boundary-count", "same-fixture-count"]:
        require((root / ("originals/B/" + name + ".exit")).read_text().strip() == "1", "failed count gate")
    for prefix in ["B", "pre_repair"]:
        for name in ["all-target-check", "baseline-all-target-check", "strict-clippy", "baseline-strict-clippy"]:
            require((root / ("originals/" + prefix + "/" + name + ".exit")).read_text().strip() == "101",
                    "failed strict build gate")
    print(json.dumps({"status": "PASS", "scope": "local integrity and retained receipts only",
                      "files": len(actual), "logical_bytes": total, "linux_unique_tests": len(names),
                       "raw_arrays_recomputed_locally": False, "review": "approved diagnostic-only, bg_69e3bc13"}))


if __name__ == "__main__":
    verify(Path(sys.argv[1]) if len(sys.argv) == 2 else Path(__file__).resolve().parent)
