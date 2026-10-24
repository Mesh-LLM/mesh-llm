# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# How to run: python3 replay_item26.py ORIGINAL NEW_REANALYSIS_DIRECTORY
"""Recollect item26-b receipts offline without changing historical evidence."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path


def snapshot(original: Path) -> dict[str, str]:
    """Hash both historical runs and their console/launch receipts."""
    paths = [p for name in ("item26-a", "item26-b")
             for p in (original.parent / name).rglob("*") if p.is_file()]
    paths += list(original.parent.glob("item26-*.console.log"))
    paths += list(original.parent.glob("item26-launch*.sh"))
    hashes = {}
    for path in sorted(paths):
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        hashes[str(path)] = digest.hexdigest()
    return hashes


def main() -> int:
    original, output = map(Path, sys.argv[1:])
    tools = Path(__file__).resolve().parent
    output.mkdir(exist_ok=False)
    before = snapshot(original)
    (output / "original-hashes-before.json").write_text(json.dumps(before, indent=2) + "\n")
    shutil.copyfile(original / "cells.txt", output / "cells.txt")
    old = [json.loads(line) for line in (original / "samples.jsonl").read_text().splitlines()]
    console = (original.parent / "item26-b.console.log").read_text().splitlines()
    server_configs = (original / "server-configs.txt").read_text().splitlines()
    inputs = json.loads((original / "inputs/inputs.json").read_text())
    commands = []
    for sample in old:
        cfg = sample["cell"].split(",")[0]
        name = next(i["name"] for i in inputs if i["length"] == sample["input_tokens"])
        tag = f"{sample['side']}-{cfg}-{name}-rep{sample['rep']}"
        source = sample["source"]
        assert f"done {tag} exit={source['rc']}" in console, tag
        args = ["--kv", sample["kv"], "--mode", sample["mode"], "--rep", str(sample["rep"]),
                "--order", sample["order"], "--position", str(sample["position"]),
                "--out", str(output / "samples.jsonl"), "--rc", str(source["rc"]),
                "--mem-log", str(original / "mem" / f"{tag}.log"), "--env=" + sample["env"]]
        match sample["side"]:
            case "ours":
                command = "sample-ours"
                assert source["report"] == str(original / "raw" / f"{tag}.json")
                args += ["--cell", sample["cell"], "--input-tokens", str(sample["input_tokens"]),
                         "--kind", source["kind"], "--report", source["report"],
                         "--expect-kv", "" if sample["kv"] == "fastest" else sample["kv"],
                         "--expect-capacity", "40960", "--inputs", str(original / "inputs/inputs.json"),
                         "--input-name", name]
            case "ninfer":
                command = "sample-ninfer"
                config = next(line for line in server_configs if line.startswith(tag + " "))
                assert config.endswith(" " + sample["env"]), tag
                assert source["trial"] == str(original / "raw" / tag / f"trial-{name}-rep{sample['rep']}.json")
                args += ["--out-dir", str(original / "raw" / tag), "--request-log", source["request_log"],
                         "--map", str(original / "raw" / f"{tag}-map.json"), "--cell-prefix", cfg]
            case _:
                raise AssertionError(sample["side"])
        argv = [sys.executable, str(tools / "stats.py"), command, *args]
        commands.append(argv)
        subprocess.run(argv, check=True)
    (output / "collector-argv.json").write_text(json.dumps(commands, indent=2) + "\n")
    new = [json.loads(line) for line in (output / "samples.jsonl").read_text().splitlines()]
    assert len(old) == len(new) == 490
    keys = [(s["cell"], s["side"], s["rep"]) for s in new]
    assert len(set(keys)) == 490
    cells = (output / "cells.txt").read_text().splitlines()
    assert len(cells) == len(set(cells)) == 35
    assert Counter(s["cell"] for s in new) == Counter({cell: 14 for cell in cells})
    assert all(s["status"] == "ok" and s["valid"] and not s["reasons"] for s in new)
    for prior, current in zip(old, new):
        assert {k: v for k, v in prior.items() if k not in ("valid", "reasons")} == {
            k: v for k, v in current.items() if k not in ("valid", "reasons")}
    result = subprocess.run(["bash", str(tools / "report.sh"), str(output), "7"], check=False)
    (output / "gate-exit.txt").write_text(f"{result.returncode}\n")
    after = snapshot(original)
    (output / "original-hashes-after.json").write_text(json.dumps(after, indent=2) + "\n")
    assert before == after
    provenance = {"original": str(original), "tools": str(tools), "python": sys.version,
                  "samples": len(new), "unique_keys": len(set(keys)), "cells": len(cells),
                  "valid_ours": sum(s["side"] == "ours" and s["valid"] for s in new),
                  "valid_ninfer": sum(s["side"] == "ninfer" and s["valid"] for s in new),
                  "nonvalidation_fields_equal": True, "original_files_unchanged": len(before),
                  "gate_exit": result.returncode,
                  "reconstruction": "run-matched.sh sample-ours/sample-ninfer argv; saved source/rc/order/position/env; console done lines and server-configs checked"}
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    report = json.loads((output / "report.json").read_text())
    lines = ["# Item26-b raw-receipt reanalysis", "",
             f"Original `{original}`; corrected tools `{tools}`.",
             "490 independently recollected samples, 245 per side, 35 cells with seven pairs each.",
             f"All {len(before)} hashed original files unchanged. Only valid/reasons fields changed.",
             f"Report/gate exit {result.returncode}; thresholds and historical timing formulas unchanged.", "",
             "## Interpretation limits", "",
             "These are diagnostic historical-v1 comparisons, not aligned end-to-end qualification.",
             "Historical ours MTP `decode_tok_s` includes draft prefill; NInfer decode excludes it.",
             "`fastest` maps ours BF16 MTP4 to NInfer FP8 MTP4 + `--lm-head-draft`.",
             "It is not a matched-KV or proven-optimal comparison.",
             "Ours TTFT aliases target prefill; NInfer includes prepare. Plain session allocation is",
             "outside sequence timing; MTP includes allocation. Server prompt token IDs remain unavailable;",
             "counts and rendered-text SHA do not prove token-ID identity. Explicit full-prompt warmups",
             "are checked, but NInfer also has mandatory hi/4 startup warmup and different graph behavior.",
             "Gate completeness does not resolve these limits, quality, or peak-memory qualification.", "",
             "## Per-profile/input results", "",
             "Each metric is ours median / NInfer median; paired median ratio; conservative 95% CI",
             "envelope of bootstrap and log-t intervals. Latencies in ms, decode in tok/s.",
             "Ratios below 1 favor ours for latency; above 1 favor ours for decode.", "",
             "| Profile,input | Prefill | TTFT | Decode | Full request | Verdict |",
             "|---|---|---|---|---|---|"]
    for cell in report["cells"]:
        values = []
        for row in cell["metrics"]:
            if row["gating"]:
                lo = min(row["boot_ci"][0], row["t_ci"][0])
                hi = max(row["boot_ci"][1], row["t_ci"][1])
                values.append(f"{row['ours_median']:.2f}/{row['ninfer_median']:.2f}; {row['ratio']:.4f} [{lo:.4f},{hi:.4f}]")
        lines.append("| " + " | ".join([cell["cell"], *values, cell["verdict"]]) + " |")
    (output / "analysis.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(provenance, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
