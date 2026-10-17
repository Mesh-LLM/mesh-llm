#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: uv run qa-a-verify.py QA_ROOT
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path


def main() -> None:
    root = Path(sys.argv[1])
    records = []
    for line in (root / "plan.tsv").read_text().splitlines():
        tag, fixture, graph, spec, limit, kv = line.split("\t")
        if int(limit) == 1:
            continue
        for build in ("control", "instrumented"):
            stem = root / "raw" / f"{tag}-{build}"
            raw = json.loads(stem.with_suffix(".json").read_text())
            stream = raw["execution"]["stream_forward"]
            assert stream["kv_dtype"] == kv
            assert stream["max_rows"] == min(len(raw["prompt_token_ids"]), 2048)
            expected_mode = "on" if graph == "auto" else "off"
            assert stream["decode_graph"]["mode"] == expected_mode
            if spec != "off":
                assert stream["verify_graph"]["mode"] == expected_mode
            if graph == "off":
                assert stream["decode_graph"]["launches"] == 0
                if spec != "off":
                    assert stream["verify_graph"]["launches"] == 0
            else:
                assert stream["decode_graph"]["launches"] > 0
                if spec != "off" and fixture != "tokens-eos-pending" and int(limit) > 2:
                    assert stream["verify_graph"]["launches"] > 0
            if kv == "fp8":
                assert stream["kv_fp8_direct"]["verify_kernel"]["requested"] == "v1"
                assert stream["kv_fp8_direct"]["verify_kernel"]["selected"] == 0
                assert stream["kv_fp8_direct_launches"] > 0
            env = dict(entry.split("=", 1) for entry in stem.with_suffix(".env").read_text().splitlines())
            assert env["CUDA_VISIBLE_DEVICES"] == "0"
            if not fixture.startswith("tokens-eos-"):
                assert "MESH_SPECIALIZE_SPECULATION_STOP" not in env
            rep = raw["repetitions"][0]
            if fixture.startswith("tokens-eos-"):
                assert rep["generated_token_ids"][-1] == 248046
                if fixture == "tokens-eos-short":
                    assert rep["generated_token_ids"] == [26108, 248046]
                    assert rep["speculation"]["discarded_after_stop"] == int(spec[-1])
                else:
                    assert rep["generated_token_ids"] == [248046]
            records.append({"case": stem.name, "status": "PASS", "graph_launches": stream["decode_graph"]["launches"],
                            "verify_launches": stream.get("verify_graph", {}).get("launches"),
                            "outputs": len(rep["generated_token_ids"]), "final_cursor": rep["final_cursor_past"]})
    assert len(records) == 104
    checked = subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=root, check=True, capture_output=True, text=True)
    units = {}
    for unit in ("ninfer-qwen38", "battlecity-comfy", "commit-wall-qa-a3-20261017"):
        units[unit] = subprocess.check_output(["systemctl", "--user", "show", unit + ".service", "-p", "ActiveState", "-p", "SubState", "-p", "MainPID", "-p", "Result", "-p", "ExecMainStatus", "-p", "ControlGroup"], text=True)
    assert "MainPID=0" in units["commit-wall-qa-a3-20261017"]
    assert "Result=success" in units["commit-wall-qa-a3-20261017"]
    assert "ActiveState=active" in units["ninfer-qwen38"]
    assert "ActiveState=inactive" in units["battlecity-comfy"]
    health = subprocess.check_output(["curl", "-s", "-o", "/dev/null", "-w", "%{http_code}", "--max-time", "5", "http://127.0.0.1:1235/health"], text=True)
    assert health == "200"
    result = {"status": "PASS", "checked_successful_invocations": 104, "invalid_probes": 2,
              "hash_check_rc": checked.returncode, "services": units, "health": health,
              "cases": records, "qa_receipt_index_sha256": hashlib.sha256((root / "SHA256SUMS").read_bytes()).hexdigest()}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
