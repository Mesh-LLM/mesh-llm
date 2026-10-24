#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# How to run: python3 artifact_binding.py OUT [--check].
"""Hash the executed artifacts and freeze the prompt, plan, and template before isolation."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    out = Path(sys.argv[1])
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if sys.argv[2:] == ["--check"]:
        for key, entry in manifest["artifact_binding"].items():
            if sha(Path(entry["path"])) != entry["sha256"]:
                raise SystemExit(f"artifact changed during run: {key}")
        return 0
    work = Path(os.environ["WORK"])
    artifacts = {
        "xtask": Path(os.environ["OURS_XTASK"]),
        "ptx": Path(os.environ["PTX"]),
        "model": Path(os.environ["MODEL"]),
        "serve": Path(os.environ["NINFER"]) / "build/apps/ninfer-serve",
        "ninfer_xtask": Path(os.environ["NINFER_XTASK"]),
        "prompts": work / "matched-prompts.json",
        "plan": work / "ninfer-plan.json",
        "template": work / "chat_template.jinja",
    }
    bindings = {}
    for key, path in artifacts.items():
        actual = sha(path)
        expected = os.environ.get(f"EXPECTED_{key.upper()}_SHA256", actual)
        if actual != expected:
            raise SystemExit(f"{key}: sha256 {actual} != expected {expected}")
        bindings[key] = {"path": str(path), "sha256": actual, "expected_sha256": expected}
    prompts = json.loads(artifacts["prompts"].read_text())
    if bindings["template"]["sha256"] != prompts["template_sha256"]:
        raise SystemExit("chat template does not match frozen prompt provenance")
    frozen = out / "frozen"
    frozen.mkdir()
    for key in ("prompts", "plan", "template"):
        target = frozen / artifacts[key].name
        shutil.copyfile(artifacts[key], target)
        bindings[f"frozen_{key}"] = {"path": str(target), "sha256": sha(target)}
        if bindings[f"frozen_{key}"]["sha256"] != bindings[key]["sha256"]:
            raise SystemExit(f"{key} changed during freeze")
    manifest["artifact_binding"] = bindings
    manifest["runner_scripts_sha256"] = {
        path.name: sha(path) for path in sorted(Path(__file__).parent.iterdir())
        if path.suffix in (".py", ".sh")
    }
    manifest["prompt_identity"] = "DOCUMENTED-LIMIT: server IDs unavailable; text SHA and counts"
    manifest["metric_boundary"] = "historical-v1; see AUDIT.md finding 7"
    manifest["warmup_policy"] = "full prompt + 2/3/6 outputs for mtp0/mtp1/mtp4; NInfer internal hi/4 remains"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
