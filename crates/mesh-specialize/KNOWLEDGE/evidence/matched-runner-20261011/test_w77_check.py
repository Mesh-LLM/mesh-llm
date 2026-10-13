from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import w77_check as checker


class CheckerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.out = self.root / "out"
        self.out.mkdir()
        self.manifest_path = self.root / "manifest.json"
        model = self.root / "model"
        model.write_bytes(b"small model")
        tokens = self.root / "tokens.txt"
        tokens.write_bytes(b"1,2,3\n")
        self.manifest = {
            "schema": "w77-revision-identity-v1",
            "model": {"path": "model", "sha256": checker.file_hash(model)},
            "roles": {},
            "cases": [{"id": "short", "tokens": "@tokens.txt",
                       "tokens_sha256": checker.file_hash(tokens), "prompt_tokens": 3,
                       "kv": "bf16", "mode": "mtp4", "output_tokens": 3}],
        }
        self.report_paths = {}
        self.receipt_paths = {}
        for role, revision in (("baseline", "292fdcc76"), ("candidate", "af444843b")):
            identity = {"revision": revision}
            for key in ("xtask", "ptx"):
                path = self.root / f"{role}.{key}"
                path.write_bytes(f"{role} {key}".encode())
                identity[key] = path.name
                identity[key + "_sha256"] = checker.file_hash(path)
            self.manifest["roles"][role] = identity
            report = {
                "completed": True, "status": "completed", "error": None,
                "model_source": {"source_sha256": self.manifest["model"]["sha256"]},
                "ptx_sha256": identity["ptx_sha256"], "prompt_token_ids": [1, 2, 3],
                "prompt_tokens": 3, "fixed_output_tokens": 3, "configured_capacity": 7,
                "repetition_count": 1, "speculation_mode": "mtp4",
                "execution": {"stream_forward": {"kv_dtype": "bf16",
                              "decode_graph": {"captures": 0, "replays": 2},
                              "verify_graph": {"captures": 2, "replays": 0}}},
                "repetitions": [{"generated_token_ids": [5, 6, 7],
                                 "speculation": {"verify_argmax_chain_equal": True}}],
            }
            receipt = {key: identity[key] for key in ("revision", "xtask_sha256", "ptx_sha256")}
            receipt.update(rc=0, tokens_sha256=self.manifest["cases"][0]["tokens_sha256"],
                           kv="bf16", mode="mtp4")
            self.report_paths[role] = self.out / f"short.{role}.json"
            self.receipt_paths[role] = self.out / f"short.{role}.run.json"
            self.save(self.report_paths[role], report)
            self.save(self.receipt_paths[role], receipt)
        self.save(self.manifest_path, self.manifest)
        self.save(self.out / "cleanup.json", {"restored": True, "health_http": 200,
                                             "owned_processes_stopped": True, "ninfer_was_active": True})

    def save(self, path: Path, value) -> None:
        path.write_text(json.dumps(value), encoding="utf-8")

    def run_cli(self, command: str) -> subprocess.CompletedProcess:
        args = [sys.executable, str(Path(checker.__file__)), command,
                "--manifest", str(self.manifest_path), "--out", str(self.out)]
        if command == "pair":
            args.extend(["--case", "short"])
        return subprocess.run(args, capture_output=True, text=True, check=False)

    def test_passes_when_complete_evidence_matches(self) -> None:
        completed = self.run_cli("pair")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        result = checker.read_json(self.out / "short.pair.json")
        self.assertTrue(result["valid"])
        self.assertIsNone(result["first_mismatch"])
        self.assertEqual(result["evidence"]["baseline"]["generated_sha256_le_u32"],
                         hashlib.sha256(b"\x05\0\0\0\x06\0\0\0\x07\0\0\0").hexdigest())
        self.assertEqual(result["evidence"]["baseline"]["report"]["execution"]
                         ["stream_forward"]["decode_graph"], {"captures": 0, "replays": 2})

    def test_rejects_when_report_contract_dimension_changes(self) -> None:
        path = self.report_paths["candidate"]
        original = checker.read_json(path)
        mutations = [
            (("completed",), None), (("completed",), False), (("completed",), 1),
            (("status",), "failed"), (("status",), None), (("error",), ""),
            (("ptx_sha256",), "0" * 64), (("model_source", "source_sha256"), "0" * 64),
            (("prompt_token_ids",), [1, 2, 4]), (("prompt_token_ids",), [True, 2, 3]),
            (("prompt_tokens",), 3.0), (("fixed_output_tokens",), 4),
            (("fixed_output_tokens",), None), (("repetition_count",), True),
            (("repetitions",), []), (("repetitions",), [{}, {}]),
            (("repetitions", 0, "generated_token_ids"), [5, 6]),
            (("repetitions", 0, "generated_token_ids"), [5, 6, -1]),
            (("repetitions", 0, "generated_token_ids"), [5, 6, 2**32]),
            (("repetitions", 0, "generated_token_ids"), [5, 6, "7"]),
            (("repetitions", 0, "generated_token_ids"), [5, 6, True]),
            (("repetitions", 0, "speculation", "verify_argmax_chain_equal"), False),
            (("repetitions", 0, "speculation", "verify_argmax_chain_equal"), 1),
            (("speculation_mode",), "off"), (("execution", "stream_forward", "kv_dtype"), "fp8"),
            (("configured_capacity",), 0), (("configured_capacity",), -1),
            (("configured_capacity",), 8), (("configured_capacity",), True),
            (("execution", "stream_forward"), []), (("model_source",), None),
        ]
        for keys, value in mutations:
            with self.subTest(keys=keys, value=value):
                report = copy.deepcopy(original)
                target = report
                for key in keys[:-1]:
                    target = target[key]
                target[keys[-1]] = value
                self.save(path, report)
                result = checker.pair(self.manifest_path, self.out, "short")
                self.assertFalse(result["valid"])
                self.assertTrue(result["reasons"])

    def test_rejects_when_receipt_dimension_changes(self) -> None:
        path = self.receipt_paths["baseline"]
        original = checker.read_json(path)
        for key in original:
            for value in (None, False, "wrong"):
                with self.subTest(key=key, value=value):
                    self.save(path, dict(original, **{key: value}))
                    self.assertFalse(checker.pair(self.manifest_path, self.out, "short")["valid"])
        self.save(path, dict(original, rc=11))
        self.assertNotEqual(self.run_cli("pair").returncode, 0)

    def test_rejects_when_actual_artifact_changes(self) -> None:
        for name in ("model", "tokens.txt", "baseline.xtask", "candidate.ptx"):
            with self.subTest(name=name):
                path = self.root / name
                original = path.read_bytes()
                path.write_bytes(original + b"changed")
                self.assertFalse(checker.pair(self.manifest_path, self.out, "short")["valid"])
                path.write_bytes(original)

    def test_rejects_when_input_syntax_is_invalid_even_with_matching_hash(self) -> None:
        for raw in (b"1,2,-3", b"1,2,", b"", b"1,2,3.0", b"1,2,4294967296"):
            with self.subTest(raw=raw):
                path = self.root / "tokens.txt"
                path.write_bytes(raw)
                self.manifest["cases"][0]["tokens_sha256"] = checker.file_hash(path)
                self.save(self.manifest_path, self.manifest)
                self.assertFalse(checker.pair(self.manifest_path, self.out, "short")["valid"])

    def test_records_first_mismatch_when_output_differs(self) -> None:
        path = self.report_paths["candidate"]
        report = checker.read_json(path)
        report["repetitions"][0]["generated_token_ids"] = [5, 9, 8]
        self.save(path, report)
        result = checker.pair(self.manifest_path, self.out, "short")
        self.assertEqual(result["first_mismatch"], {"index": 1, "baseline": 6, "candidate": 9})
        self.assertFalse(result["valid"])

    def test_rejects_when_json_is_missing_malformed_or_ambiguous(self) -> None:
        path = self.report_paths["candidate"]
        for raw in ('[]', '{', '{"completed":true,"completed":false}', '{"x":NaN}', '{"x":1e999}'):
            with self.subTest(raw=raw):
                path.write_text(raw)
                self.assertFalse(checker.pair(self.manifest_path, self.out, "short")["valid"])
        path.unlink()
        self.assertFalse(checker.pair(self.manifest_path, self.out, "short")["valid"])

    def test_final_passes_when_ninfer_was_active_and_restored_healthy(self) -> None:
        self.assertEqual(self.run_cli("pair").returncode, 0)
        completed = self.run_cli("final")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertTrue(checker.read_json(self.out / "result.json")["valid"])

    def test_final_passes_when_ninfer_was_inactive_and_health_is_zero(self) -> None:
        self.save(self.out / "cleanup.json", {"restored": True, "health_http": 0,
                                             "owned_processes_stopped": True, "ninfer_was_active": False})
        self.assertEqual(self.run_cli("pair").returncode, 0)
        completed = self.run_cli("final")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertTrue(checker.read_json(self.out / "result.json")["valid"])

    def test_final_rejects_when_pair_is_missing(self) -> None:
        self.assertNotEqual(self.run_cli("final").returncode, 0)

    def test_final_rejects_when_success_is_stale(self) -> None:
        checker.pair(self.manifest_path, self.out, "short")
        self.save(self.receipt_paths["candidate"], {"rc": 0})
        self.assertNotEqual(self.run_cli("final").returncode, 0)
        self.assertFalse(checker.read_json(self.out / "short.pair.json")["valid"])

    def test_final_rejects_when_cleanup_dimension_changes(self) -> None:
        checker.pair(self.manifest_path, self.out, "short")
        for was_active in (True, False):
            original = {"restored": True, "owned_processes_stopped": True,
                        "ninfer_was_active": was_active, "health_http": 200 if was_active else 0}
            mutations = [("ninfer_was_active", value) for value in (None, 0, 1, "true", "false", [], {})]
            mutations += [("health_http", value) for value in
                          (None, False, True, "200", "0", 200.0, 0.0, 0 if was_active else 200)]
            mutations += [(key, value) for key in ("restored", "owned_processes_stopped")
                          for value in (None, False, 1, "true")]
            for key, value in mutations:
                with self.subTest(was_active=was_active, key=key, value=value):
                    self.save(self.out / "cleanup.json", dict(original, **{key: value}))
                    self.assertEqual(checker.final(self.manifest_path, self.out), 1)
            for key in original:
                with self.subTest(was_active=was_active, missing=key):
                    cleanup = dict(original)
                    del cleanup[key]
                    self.save(self.out / "cleanup.json", cleanup)
                    self.assertEqual(checker.final(self.manifest_path, self.out), 1)

    def test_final_rejects_when_case_ids_are_missing_or_duplicate(self) -> None:
        for cases in ([], [{}], self.manifest["cases"] * 2):
            with self.subTest(cases=cases):
                self.save(self.manifest_path, dict(self.manifest, cases=cases))
                self.assertEqual(checker.final(self.manifest_path, self.out), 1)

    def test_rejects_when_required_report_field_is_missing(self) -> None:
        path = self.report_paths["candidate"]
        original = checker.read_json(path)
        for key in set(original) - {"status", "error"}:
            with self.subTest(key=key):
                report = copy.deepcopy(original)
                del report[key]
                self.save(path, report)
                self.assertFalse(checker.pair(self.manifest_path, self.out, "short")["valid"])

    def test_final_rechecks_when_artifact_changes_after_success(self) -> None:
        checker.pair(self.manifest_path, self.out, "short")
        (self.root / "candidate.xtask").write_bytes(b"changed")
        self.assertEqual(checker.final(self.manifest_path, self.out), 1)

    def test_final_rejects_when_cleanup_is_missing(self) -> None:
        checker.pair(self.manifest_path, self.out, "short")
        (self.out / "cleanup.json").unlink()
        self.assertEqual(checker.final(self.manifest_path, self.out), 1)

    def test_accepts_when_status_is_absent_and_mode_is_off(self) -> None:
        self.manifest["cases"][0]["mode"] = "off"
        self.save(self.manifest_path, self.manifest)
        for role in checker.ROLES:
            report = checker.read_json(self.report_paths[role])
            del report["status"]
            report["speculation_mode"] = "off"
            del report["repetitions"][0]["speculation"]
            self.save(self.report_paths[role], report)
            receipt = checker.read_json(self.receipt_paths[role])
            receipt["mode"] = "off"
            self.save(self.receipt_paths[role], receipt)
        self.assertTrue(checker.pair(self.manifest_path, self.out, "short")["valid"])


if __name__ == "__main__":
    unittest.main()
