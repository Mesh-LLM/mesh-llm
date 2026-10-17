# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# How to run: python3 -m unittest discover -s . -p test_contract.py
"""Offline regression checks for prompt binding and runner exit propagation."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

from prompt_contract import check_ninfer_prompt, check_ours_prompt, matched_plan, render, text_sha

HERE = Path(__file__).resolve().parent


class ContractTests(unittest.TestCase):
    def test_request_accepted_when_archived_body_matches_plan(self) -> None:
        # Given the baseline driver's actual top-level request_body schema.
        body = {"model": "test", "messages": [{"role": "user", "content": "text"}],
                "max_tokens": 256, "temperature": 0}
        entry = {"request_body": body, "user_text": "text",
                 "rendered_prompt_sha256": text_sha(render("text"))}
        trial = {"request_body": body, "observation": {}, "error": None}
        # When validating the archived submitted body, without a request key.
        reasons = check_ninfer_prompt(trial, entry)
        # Then a matching request is admitted.
        self.assertEqual(reasons, [])

    def test_request_rejected_when_archived_body_is_missing(self) -> None:
        # Given a receipt missing the actual request_body field.
        body = {"messages": [{"role": "user", "content": "text"}]}
        entry = {"request_body": body, "user_text": "text",
                 "rendered_prompt_sha256": text_sha(render("text"))}
        # When a legacy-looking request field cannot substitute for it.
        reasons = check_ninfer_prompt({"request": {"body": body}}, entry)
        # Then the missing body is rejected even when that other field matches.
        self.assertIn("archived NInfer request differs from bound plan", reasons)

    def test_hash_mismatch_when_binding_artifacts(self) -> None:
        # Given files whose actual hashes differ from an operator's expected hash.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "manifest.json").write_text("{}")
            artifact = root / "artifact"
            artifact.write_text("binary fixture")
            env = dict(os.environ, WORK=temp, OURS_XTASK=str(artifact), PTX=str(artifact),
                       MODEL=str(artifact), NINFER=temp, NINFER_XTASK=str(artifact),
                       EXPECTED_XTASK_SHA256="0" * 64)
            # When binding before service isolation.
            result = subprocess.run(["python3", str(HERE / "artifact_binding.py"), temp],
                                    env=env, capture_output=True, text=True, check=False)
            # Then the run refuses the artifact before freezing inputs.
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse((root / "frozen").exists())

    def test_request_mismatch_when_counts_could_match(self) -> None:
        # Given an archived request with a different prompt of the same size.
        entry = {"request_body": {"messages": ["expected"]}, "user_text": "expected",
                 "rendered_prompt_sha256": text_sha(render("expected"))}
        # When validating the submitted body.
        reasons = check_ninfer_prompt({"request_body": {"messages": ["different"]}}, entry)
        # Then count equality cannot admit it.
        self.assertIn("archived NInfer request differs from bound plan", reasons)

    def test_id_mismatch_when_prompt_count_matches(self) -> None:
        # Given equal-length token lists with one changed ID.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            inputs = root / "inputs"
            inputs.mkdir()
            path = inputs / "inputs.json"
            path.write_text(json.dumps([{"name": "test", "tokens": [1, 2]}]))
            (root / "manifest.json").write_text(json.dumps({"artifact_binding": {"ptx": {"sha256": "abc"}}}))
            report = {"prompt_token_ids": [1, 3], "ptx_sha256": "abc",
                      "warmup": {"input_token_ids": [1, 2]}}
            # When validating the report.
            reasons = check_ours_prompt(report, Namespace(inputs=str(path), input_name="test"))
            # Then the ID mismatch invalidates the sample.
            self.assertEqual(reasons, ["ours prompt_token_ids differ from frozen input"])

    def test_full_prompt_warmup_when_building_plan(self) -> None:
        # Given a single-turn frozen prompt and an unrelated old warmup.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            body = {"model": "test", "messages": [{"role": "user", "content": "text"}],
                    "chat_template_kwargs": {"enable_thinking": False}}
            source, inputs = root / "source.json", root / "inputs.json"
            source.write_text(json.dumps({"requests": [{"id": "test-r1", "body": body}]}))
            inputs.write_text(json.dumps([{"name": "test", "length": 2, "user_text": "text"}]))
            # When building an MTP4 cell plan.
            plan, _ = matched_plan(Namespace(source=str(source), inputs=str(inputs), names="test",
                                             mode="mtp4", rep=1, port=18235))
            # Then warmup uses the measured prompt and six outputs, not 512 outputs.
            warmup, measured = (r["body"] for r in plan["requests"])
            self.assertEqual(warmup, dict(measured, max_tokens=6))

    def test_report_exit_when_replaying_archived_samples(self) -> None:
        # Given committed happy and failing seven-pair evidence.
        proof = HERE.parent / "optimization-runner-20261013/cli-proof-B"
        for case, expected in (("happy", 0), ("failure", 1)):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                for name in ("samples.jsonl", "cells.txt"):
                    (root / name).write_bytes((proof / case / name).read_bytes())
                # When running the same report/gate path used by the GPU runner.
                result = subprocess.run(["bash", str(HERE / "report.sh"), str(root), "7"],
                                        capture_output=True, text=True, check=False)
                # Then FAIL exits nonzero and happy exits zero.
                self.assertEqual(result.returncode, expected, result.stderr)
                self.assertEqual(json.loads((root / "gate.json").read_text())["verdict"],
                                 "PASS" if expected == 0 else "FAIL")


if __name__ == "__main__":
    unittest.main()
