from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from report_gate_models import Json
from report_gate_parse import decode, mapping, sequence
from test_report_gate import CELL, HERE, archived_report, fixture_rows


class ReportGateMetricCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        archived = archived_report(self.root, (1.1,) * 7)
        self.assertEqual(archived.returncode, 0, archived.stderr)

    def report_rows(self) -> tuple[dict[str, Json], dict[str, Json]]:
        root = mapping(decode((self.root / 'report.json').read_text()))
        cell = mapping(sequence(root['cells'])[0])
        return root, cell

    def run_gate(self) -> tuple[subprocess.CompletedProcess[str], dict[str, Json]]:
        output = self.root / 'gate.json'
        completed = subprocess.run(
            [sys.executable, str(HERE / 'report_gate.py'), '--report', str(self.root / 'report.json'),
             '--samples', str(self.root / 'samples.jsonl'), '--expect-cells', str(self.root / 'cells.txt'),
             '--out', str(output)], capture_output=True, text=True, check=False)
        return completed, mapping(decode(output.read_text()))

    def assert_cli_failure(self) -> None:
        completed, result = self.run_gate()
        self.assertEqual(completed.returncode, 1)
        self.assertEqual(result['verdict'], 'FAIL')
        self.assertFalse(result['complete'])

    def test_unknown_non_gating_metric_fails_at_cli(self) -> None:
        root, cell = self.report_rows()
        rows = sequence(cell['metrics'])
        unknown = dict(mapping(rows[0]))
        unknown.update(metric='unrecognized_latency_ms', gating=False, direction='info',
                       n=0, ours_median=None, ninfer_median=None, ratio=None,
                       boot_ci=None, t_ci=None, verdict='n/a')
        cell['metrics'] = [*rows, unknown]
        (self.root / 'report.json').write_text(json.dumps(root), encoding='utf-8')

        self.assert_cli_failure()

    def test_unknown_gating_metric_fails_at_cli(self) -> None:
        root, cell = self.report_rows()
        rows = sequence(cell['metrics'])
        unknown = dict(mapping(rows[0]))
        unknown.update(metric='unrecognized_latency_ms', gating=True, direction='info',
                       n=0, ours_median=None, ninfer_median=None, ratio=None,
                       boot_ci=None, t_ci=None, verdict='n/a')
        cell['metrics'] = [*rows, unknown]
        (self.root / 'report.json').write_text(json.dumps(root), encoding='utf-8')

        self.assert_cli_failure()

    def test_duplicate_required_metric_fails_at_cli(self) -> None:
        root, cell = self.report_rows()
        rows = sequence(cell['metrics'])
        cell['metrics'] = [*rows, dict(mapping(rows[0]))]
        (self.root / 'report.json').write_text(json.dumps(root), encoding='utf-8')

        self.assert_cli_failure()

    def test_duplicate_informational_metric_fails_at_cli(self) -> None:
        root, cell = self.report_rows()
        informational = dict(mapping(sequence(cell['metrics'])[0]))
        informational.update(metric='graph_captures', direction='info', gating=False,
                             n=0, ours_median=None, ninfer_median=None, ratio=None,
                             boot_ci=None, t_ci=None, verdict='n/a')
        cell['metrics'] = [*sequence(cell['metrics']), informational, dict(informational)]
        (self.root / 'report.json').write_text(json.dumps(root), encoding='utf-8')

        self.assert_cli_failure()

    def test_null_informational_metrics_and_additive_metadata_are_accepted(self) -> None:
        samples = fixture_rows((1.1,) * 7)
        (self.root / 'samples.jsonl').write_text(
            ''.join(json.dumps(row) + '\n' for row in samples), encoding='utf-8')
        root, cell = self.report_rows()
        root['producer_note'] = 'unrelated additive metadata'
        cell['extension_note'] = {'source': 'fixture'}
        (self.root / 'report.json').write_text(json.dumps(root), encoding='utf-8')
        completed, result = self.run_gate()

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(result['verdict'], 'PASS')
        self.assertTrue(result['complete'])


if __name__ == '__main__':
    unittest.main()
