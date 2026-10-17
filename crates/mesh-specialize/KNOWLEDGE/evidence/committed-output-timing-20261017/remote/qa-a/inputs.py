#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["pydantic>=2,<3"]
# ///
# How to run: uv run qa-a-inputs.py ROOT
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Final

from pydantic import JsonValue, RootModel

CONTROL: Final = Path("/home/ndizazzo/dev/mesh/worktrees/item26-matrix-20261017.EoD2WZ")
MODEL: Final = Path("/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    root = Path(sys.argv[1])
    out = root / "qa-a"
    source = json.loads((root / "manifest.json").read_text())
    result = json.loads((root / "result.json").read_text())
    assert source["control_root"] == str(CONTROL)
    assert source["control_source_revision"] == "ebedf30c9be4f45641a02c71aa7606d1d584eef9"
    assert source["baseline_archive_vs_git_differences"] == []
    assert source["device_source_differences"] == []
    assert source["build_input_differences"] == []
    assert result["clippy_matches_untouched_baseline"] is True
    expected = {
        root / "bundle/xtask": "0bd7c3494e0e53db83e4cef889b6f32f6634428a29763dc22016336caa43a980",
        CONTROL / "bundle/xtask": "e480510f5197c7349d32246f38246307850bbc11bfdc3d59abc41594864cdff1",
        root / "bundle/probes.ptx": "0dd8e1fd2c04372423587e20c79b2145a71c70dffe05791e5055f5f3534b828e",
        CONTROL / "bundle/probes.ptx": "0dd8e1fd2c04372423587e20c79b2145a71c70dffe05791e5055f5f3534b828e",
        MODEL: "74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82",
        CONTROL / "source.tar": source["control_hashes_verified"]["source.tar"],
    }
    hashes = {str(path): digest(path) for path in expected}
    assert hashes == {str(path): value for path, value in expected.items()}
    (out / "fixtures").mkdir()
    fixtures = {}
    for name, count in [("story-128", 106), ("pg19-8k", 8192), ("tokens-eos-pending", 26), ("tokens-eos-short", 25)]:
        original = root / "fixtures" / f"{name}.txt"
        frozen = out / "fixtures" / original.name
        shutil.copyfile(original, frozen)
        tokens = [int(token) for token in frozen.read_text().strip().split(",")]
        assert len(tokens) == count and all(0 <= token < 248320 for token in tokens)
        entries = source["prompts"] + source["eos_fixtures"]
        entry = next(item for item in entries if item["csv_path"] == str(original))
        assert digest(frozen) == entry.get("csv_sha256", entry.get("sha256"))
        fixtures[name] = {"path": str(frozen), "count": count, "sha256": digest(frozen)}
    for name in ("manifest.json", "result.json"):
        shutil.copyfile(root / name, out / f"parent-{name}")
        hashes[str(root / name)] = digest(root / name)
    pairs = []
    for graph in ("auto", "off"):
        for spec in ("off", "mtp1", "mtp4"):
            for limit in (2, 3, 4, 5, 6, 256):
                pairs.append(("story-128", graph, spec, limit, "bf16"))
            pairs.append(("pg19-8k", graph, spec, 256, "bf16"))
        for spec in ("mtp1", "mtp4"):
            for fixture in ("tokens-eos-pending", "tokens-eos-short"):
                pairs.append((fixture, graph, spec, 16, "bf16"))
        pairs.append(("pg19-8k", graph, "mtp4", 256, "fp8"))
    with (out / "plan.tsv").open("x") as stream:
        for fixture, graph, spec, limit, kv in [("story-128", "auto", "off", 1, "bf16"), *pairs]:
            tag = f"{fixture}-{graph}-{spec}-{limit}-{kv}"
            stream.write(f"{tag}\t{fixture}\t{graph}\t{spec}\t{limit}\t{kv}\n")
    receipt = {
        "root": str(out), "hashes": hashes, "fixtures": fixtures,
        "planned_invocations": 106, "planned_success_pairs": 52,
        "capacity": 40960, "gpu": 0, "control_source_correspondence": source,
        "linux_clippy": {"status": "baselineFAIL", "matches_baseline": True},
        "scope": "same-engine control-vs-instrumented accepted-output timer QA only; not aligned cross-engine qualification, TTFT, full-request latency, or an overhead measurement",
        "fp8_decode": "default v1; all inherited MESH_SPECIALIZE_* cleared",
    }
    RootModel[dict[str, JsonValue]].model_validate(receipt)
    (out / "manifest.json").write_text(json.dumps(receipt, indent=2) + "\n")
    bindings = {**hashes, **{item["path"]: item["sha256"] for item in fixtures.values()}}
    (out / "input-bindings.sha256").write_text("".join(f"{value}  {path}\n" for path, value in bindings.items()))
    print("preflight hashes, correspondence and fixture lengths PASS; 106 invocations planned")


if __name__ == "__main__":
    main()
