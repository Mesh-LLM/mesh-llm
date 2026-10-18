#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 -B verify.py [PACKAGE]. No writes or remote access.
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import stat
import sys
from typing import Final, TypeAlias

Json: TypeAlias = None | bool | int | float | str | list["Json"] | dict[str, "Json"]
REPORT: Final = "72a3e3156b8ade6538ec8a57782e991e88da43860b6c5fd148ac29f1d20e811b"
ORDER: Final = "fe5eccb18b3181f607f644c15f57710111b0e7a9019e066c117f0df853e0ac65"
FIELDS: Final = dict(zip(["S0", "H0", "Q", "K", "full_conv", "beta", "decay", "prepared_history", "readout_bf16", "readout_fp32"], [3145728, 61440, 16384, 16384, 40960, 192, 384, 61440, 24576, 49152]))


class InvalidEvidence(Exception):
    pass


def require(condition: bool, context: str) -> None:
    if not condition:
        raise InvalidEvidence(context)


def pairs(items: list[tuple[str, Json]]) -> dict[str, Json]:
    result = dict(items)
    require(len(result) == len(items), "duplicate JSON key")
    return result


def constant(value: str) -> None:
    raise InvalidEvidence("nonfinite JSON: " + value)


def load(path: Path) -> Json:
    return json.loads(path.read_bytes(), object_pairs_hook=pairs, parse_constant=constant)


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def safe(name: str) -> bool:
    path = PurePosixPath(name)
    return bool(name) and not path.is_absolute() and all(part not in ("", ".", "..") for part in name.split("/")) and "\\" not in name and "\x00" not in name


def digest(value: str) -> bool:
    return re.fullmatch("[0-9a-f]{64}", value) is not None


def check_gate(root: Path) -> None:
    gate = load(root / "derived/gate.json")
    require(gate["status"] == "PASS", "observed gate status")
    require(gate["state_history_comparisons"] == {"required":192,"attempted":192,"pass":192,"fail":0,"NOTRUN":0}, "observed counters")
    for key in ["independently_replayable_all_layers", "model_quality_qualified", "native_mtp_admitted", "passing_arrays_retained", "performance_claim", "safety_qualified"]:
        require(gate[key] is False, "limitation: " + key)
    for key in ["cause", "first_failure", "retention_error"]:
        require(gate[key] is None, "observed " + key)
    captures = gate["captured_layers"]
    require(len(captures) == 48, "capture count")
    for ordinal, capture in enumerate(captures):
        require(set(capture) == {"ordinal", "physical_layer", "fields"}, "capture schema")
        require(capture["ordinal"] == ordinal and capture["physical_layer"] == ordinal + ordinal // 3, "48-layer bijection")
        require([(field["name"], field["bytes"]) for field in capture["fields"]] == list(FIELDS.items()), "ten-field mapping")
        for field in capture["fields"]:
            require(set(field) == {"name", "bytes", "sha256"} and digest(field["sha256"]), "field descriptor")
    comparisons = gate["comparisons"]
    require(len(comparisons) == 1806, "comparison count")
    names = [item["name"] for item in comparisons]
    require(sha(json.dumps(names, separators=(",", ":")).encode()) == ORDER, "exact observed ordered comparison identities")
    required = [name for name in names if re.fullmatch(r"prefix[12]/layer\d+/(state|history)", name)]
    require(required == [f"prefix{prefix}/layer{ordinal + ordinal // 3}/{component}" for prefix in [1,2] for ordinal in range(48) for component in ["state","history"]], "192 ordered requirements")
    for item in comparisons:
        require(set(item) == {"name", "expected", "actual", "passed", "bytes", "first_byte"}, "comparison schema")
        require(item["passed"] is True and item["expected"] == item["actual"] and digest(item["actual"]), "comparison hash agreement")
        require(type(item["bytes"]) is int and item["bytes"] > 0 and item["first_byte"] is None, "comparison extent")


def check_receipts(root: Path) -> None:
    legacy = load(root / "derived/legacy-and-inputs.json")
    require(legacy["all_passed"] is False and legacy["native_mtp_admitted"] is False and legacy["timing_claim"] is False, "legacy FAIL preserved")
    require([case["passed"] for case in legacy["cases"]] == [False, False], "legacy cases")
    require(len(legacy["cases"][0]["fold"]["mismatched_regions"]) == 127, "serial-M1 127/128 failure")
    require(legacy["cases"][0]["verify_input"] == [760,9663], "actual accepted0 input")
    require(legacy["prompt_token_ids"] == load(root / "run/prompt.json") and len(legacy["prompt_token_ids"]) == 106, "fixture binding")
    require(legacy["depth"] == 1 and legacy["kv_dtype"] == "bf16", "frozen input geometry")
    for name, rc in [("workload-exit",1),("strict-check-exit",1),("observation-check-exit",0),("orchestration-exit",0)]:
        require(load(root / ("run/" + name + ".json"))["rc"] == rc, "distinct exit: " + name)
    require(load(root / "run/strict-check.json")["passed"] is False, "original strict checker FAIL")
    observation = load(root / "run/independent-observation.json")
    require(observation["status"] == "PASS" and observation["checker_errors"] == [] and observation["retained_arrays"] == [], "observation receipt")
    require(observation["raw_report_sha256"] == REPORT, "observation report binding")
    prior = load(root / "run/exact-prior-differences.json")
    require(prior["metadata_exclusions"] == ["/request/ptx_path", "/model_source/startup_verification_seconds"] and prior["new_section_exclusion"] == "/same_verify_recovery", "exact exclusions")
    require(prior["legacy_exact"] is True and prior["unexpected"] == [] and sorted(item["path"] for item in prior["differences"]) == sorted(prior["metadata_exclusions"]), "prior equality receipt")
    artifacts = load(root / "run/artifact-bindings.json")
    require(artifacts[legacy["request"]["artifact_path"]] == legacy["model_source"]["source_sha256"] and artifacts[legacy["request"]["ptx_path"]] == legacy["ptx_sha256"], "source/artifact input binding")
    require(load(root / "run/final-preservation.json") == {"equal":True,"files":25634,"differences":[]}, "historical preservation receipt")
    audit = load(root / "run/final-cpu-audit.json")
    require(audit["passed"] is True and audit["gpu_invocations"] == 1 and audit["cleanup"]["exact_states_restored"] is True, "completed lifecycle receipt")
    expected_exits = {"all-target-check":101,"baseline-all-target-check":101,"strict-clippy":101,"baseline-strict-clippy":101,"library-clippy":101,"baseline-library-clippy":101,"no-console-print":1,"recovery":0,"repair":0,"selected-reference":0,"linux-library":0,"baseline-linux-library":0,"xtask-parser":0}
    for name, rc in expected_exits.items():
        require((root / ("build/" + name + ".exit")).read_text().strip() == str(rc), "historical build/test exit: " + name)


def verify(root: Path) -> None:
    require(not root.is_symlink(), "package symlink")
    manifest = load(root / "manifest.json")
    require(set(manifest) == {"schema", "files"} and manifest["schema"] == 1, "manifest schema")
    declared = manifest["files"]
    actual = set()
    total = 0
    for path in root.rglob("*"):
        require(not path.is_symlink(), "symlink: " + str(path))
        require(path.is_dir() or stat.S_ISREG(path.stat().st_mode), "special file")
        if path.is_file():
            actual.add(path.relative_to(root).as_posix())
            total += path.stat().st_size
    require(total <= 2000000, "logical package budget")
    require(actual == set(declared) | {"manifest.json"}, "exact package membership")
    for name, binding in declared.items():
        require(safe(name) and set(binding) == {"bytes", "sha256"}, "unsafe path or binding schema")
        raw = (root / name).read_bytes()
        require(type(binding["bytes"]) is int and len(raw) == binding["bytes"] and digest(binding["sha256"]) and sha(raw) == binding["sha256"], "size/hash: " + name)
        if name.endswith(".json"):
            load(root / name)
    inventory = load(root / "inventory.json")
    require(inventory["review"] == "APPROVED diagnostic-only" and inventory["derived"]["sha256"] == REPORT and inventory["derived"]["bytes"] == 110521558, "original report/review binding")
    originals = set()
    for entry in inventory["entries"]:
        require(entry["original"].startswith("/") and entry["original"] not in originals and digest(entry["sha256"]) and type(entry["bytes"]) is int and entry["bytes"] >= 0, "original inventory")
        originals.add(entry["original"])
        if entry["retained"]:
            require(safe(entry["copy"]) and entry["copy"] in declared, "inventory copy membership")
            raw = (root / entry["copy"]).read_bytes()
            match entry["encoding"]:
                case "gzip":
                    raw = gzip.decompress(raw)
                case "identity":
                    pass
                case _:
                    raise InvalidEvidence("unknown encoding")
            require(len(raw) == entry["bytes"] and sha(raw) == entry["sha256"], "original copy identity")
    before = load(root / "bindings-before.json")
    require(before == load(root / "bindings-after.json"), "originals changed during collection")
    require(before == {entry["original"]:{"bytes":entry["bytes"],"sha256":entry["sha256"]} for entry in inventory["entries"]}, "before/after inventory identity")
    check_gate(root)
    check_receipts(root)


def main() -> int:
    try:
        verify(Path(sys.argv[1]) if len(sys.argv) == 2 else Path(__file__).resolve().parent)
    except (InvalidEvidence, OSError, ValueError, KeyError, TypeError, EOFError) as error:
        print("FAIL", type(error).__name__, str(error))
        return 1
    print("PASS retained integrity; 192/192 required, 1806 hash comparisons, 48 captures. Omitted arithmetic replay NOTRUN; legacy FAIL preserved; review APPROVED diagnostic-only.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
