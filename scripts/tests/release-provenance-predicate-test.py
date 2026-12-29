#!/usr/bin/env python3
"""Offline tests for scripts/release-provenance-predicate.py."""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "release-provenance-predicate.py"


def load_module():
    spec = importlib.util.spec_from_file_location("release_provenance_predicate", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class ReleaseProvenancePredicateTest(unittest.TestCase):
    def setUp(self):
        self.mod = load_module()

    def test_different_source_and_triggering_sha(self):
        pred = self.mod.build_predicate(
            server_url="https://github.com",
            repository="Mesh-LLM/mesh-llm",
            workflow_ref="Mesh-LLM/mesh-llm/.github/workflows/release.yml@refs/heads/main",
            ref="refs/heads/main",
            triggering_sha="1111111111111111111111111111111111111111",
            source_sha="2222222222222222222222222222222222222222",
            event_name="workflow_dispatch",
            run_id="42",
            run_attempt="2",
        )
        bd = pred["buildDefinition"]
        self.assertEqual(bd["buildType"], "https://actions.github.io/buildtypes/workflow/v1")
        self.assertEqual(bd["externalParameters"]["workflow"]["path"], ".github/workflows/release.yml")
        self.assertEqual(bd["externalParameters"]["workflow"]["ref"], "refs/heads/main")
        self.assertEqual(
            bd["resolvedDependencies"],
            [
                {
                    "uri": "git+https://github.com/Mesh-LLM/mesh-llm@refs/heads/main",
                    "digest": {"gitCommit": "2222222222222222222222222222222222222222"},
                },
                {
                    "uri": "git+https://github.com/Mesh-LLM/mesh-llm@refs/heads/main",
                    "digest": {"gitCommit": "1111111111111111111111111111111111111111"},
                },
            ],
        )
        self.assertEqual(
            pred["runDetails"]["metadata"]["invocationId"],
            "https://github.com/Mesh-LLM/mesh-llm/actions/runs/42/attempts/2",
        )

    def test_equal_or_empty_triggering_sha_deduplicates(self):
        for trig in ("2222222222222222222222222222222222222222", ""):
            pred = self.mod.build_predicate(
                server_url="https://github.com",
                repository="Mesh-LLM/mesh-llm",
                workflow_ref=".github/workflows/release.yml@refs/heads/main",
                ref="refs/heads/main",
                triggering_sha=trig,
                source_sha="2222222222222222222222222222222222222222",
                event_name="workflow_dispatch",
                run_id="7",
                run_attempt="1",
            )
            deps = pred["buildDefinition"]["resolvedDependencies"]
            self.assertEqual(len(deps), 1)
            self.assertEqual(deps[0]["digest"]["gitCommit"], "2222222222222222222222222222222222222222")
            self.assertEqual(
                pred["buildDefinition"]["externalParameters"]["workflow"]["path"],
                ".github/workflows/release.yml",
            )

    def test_cli_writes_valid_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "predicate.json"
            env = {
                **os.environ,
                "GITHUB_SERVER_URL": "https://github.com/",
                "GITHUB_REPOSITORY": "Mesh-LLM/mesh-llm",
                "GITHUB_WORKFLOW_REF": "Mesh-LLM/mesh-llm/.github/workflows/release.yml@refs/heads/main",
                "GITHUB_REF": "refs/heads/main",
                "GITHUB_SHA": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                "GITHUB_EVENT_NAME": "workflow_dispatch",
                "GITHUB_RUN_ID": "99",
                "GITHUB_RUN_ATTEMPT": "1",
            }
            subprocess.run(
                [sys.executable, str(SCRIPT), "--source-sha", "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", "--output", str(out)],
                env=env,
                check=True,
            )
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(
                data["buildDefinition"]["resolvedDependencies"][0]["digest"]["gitCommit"],
                "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            )


if __name__ == "__main__":
    unittest.main()
