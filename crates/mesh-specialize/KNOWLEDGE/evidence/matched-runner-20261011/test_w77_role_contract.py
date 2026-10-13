from __future__ import annotations

import unittest

import test_w77_check as fixtures
import w77_check as checker


class RoleContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.evidence = fixtures.CheckerTests()
        self.evidence.setUp()
        self.addCleanup(self.evidence.doCleanups)

    def reject_conflict(self, key: str, value: checker.JSON, command: str) -> None:
        evidence = self.evidence
        prior = checker.pair(evidence.manifest_path, evidence.out, "short")
        self.assertTrue(prior["valid"])
        for role in checker.ROLES:
            evidence.manifest["roles"][role][key] = value
            report = checker.read_json(evidence.report_paths[role])
            receipt = checker.read_json(evidence.receipt_paths[role])
            if key == "kv":
                report["execution"]["stream_forward"]["kv_dtype"] = receipt["kv"] = value
            elif key == "mode":
                report["speculation_mode"] = receipt["mode"] = value
                del report["repetitions"][0]["speculation"]
            else:
                report["fixed_output_tokens"] = value
                report["repetitions"][0]["generated_token_ids"].pop()
            evidence.save(evidence.report_paths[role], report)
            evidence.save(evidence.receipt_paths[role], receipt)
        evidence.save(evidence.manifest_path, evidence.manifest)
        completed = evidence.run_cli(command)
        self.assertNotEqual(completed.returncode, 0, completed.stderr)
        result_path = evidence.out / ("short.pair.json" if command == "pair" else "result.json")
        self.assertFalse(checker.read_json(result_path)["valid"])

    def test_pair_rejects_when_role_kv_overrides_case(self) -> None:
        self.reject_conflict("kv", "fp8", "pair")

    def test_final_rejects_when_role_kv_overrides_case(self) -> None:
        self.reject_conflict("kv", "fp8", "final")

    def test_pair_rejects_when_role_mode_disables_case_speculation(self) -> None:
        self.reject_conflict("mode", "off", "pair")

    def test_final_rejects_when_role_mode_disables_case_speculation(self) -> None:
        self.reject_conflict("mode", "off", "final")

    def test_pair_rejects_when_role_output_length_shortens_case(self) -> None:
        self.reject_conflict("output_tokens", 2, "pair")

    def test_final_rejects_when_role_output_length_shortens_case(self) -> None:
        self.reject_conflict("output_tokens", 2, "final")


if __name__ == "__main__":
    unittest.main()
