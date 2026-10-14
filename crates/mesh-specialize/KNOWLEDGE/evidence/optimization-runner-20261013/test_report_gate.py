from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from report_gate import gate
from report_gate_models import GateResult, Json, METRICS
from report_gate_parse import decode, mapping, sequence

HERE = Path(__file__).resolve().parent
ARCHIVED = HERE.parent / 'matched-runner-20261011' / 'stats.py'
CELL = 'mtp0-bf16,in=106'


def fixture_rows(scales: tuple[float, ...]) -> list[Json]:
    rows: list[Json] = []
    for rep, scale in enumerate(scales, 1):
        for side in ('ours', 'ninfer'):
            multiplier = scale if side == 'ours' else 1.0
            metrics: dict[str, Json] = {name: 100 / multiplier for name in METRICS}
            metrics['decode_tok_s'] = 100 * multiplier
            metrics.update({name: None for name in ('draft_prefill_ms', 'mtp_round_ms', 'peak_mem_mib',
                                                   'graph_captures', 'graph_replays', 'alloc_count',
                                                   'transfer_count', 'sync_count')})
            rows.append({'schema': 'matched-sample-v1', 'cell': CELL, 'side': side,
                         'rep': rep, 'kv': 'bf16', 'mode': 'mtp0', 'input_tokens': 106,
                         'status': 'ok', 'valid': True, 'reasons': [], 'metrics': metrics})
    return rows


def write_rows(path: Path, rows: list[Json]) -> None:
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')


def archived_report(root: Path, scales: tuple[float, ...]) -> subprocess.CompletedProcess[str]:
    write_rows(root / 'samples.jsonl', fixture_rows(scales))
    (root / 'cells.txt').write_text(CELL + '\n', encoding='utf-8')
    return subprocess.run([sys.executable, str(ARCHIVED), 'report', '--jsonl',
                           str(root / 'samples.jsonl'), '--expect-cells', str(root / 'cells.txt'),
                           '--out-json', str(root / 'report.json'), '--out-md', str(root / 'report.md')],
                          capture_output=True, text=True, check=False)


class ReportGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.report_path = self.root / 'report.json'
        self.sample_path = self.root / 'samples.jsonl'
        completed = archived_report(self.root, (1.1,) * 7)
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def result(self) -> GateResult:
        return gate(self.report_path, self.sample_path, ((CELL,), 7))

    def rows(self) -> list[Json]:
        return [decode(line) for line in self.sample_path.read_text().splitlines()]

    def report_rows(self) -> tuple[dict[str, Json], dict[str, Json]]:
        root = mapping(decode(self.report_path.read_text()))
        cell = mapping(sequence(root['cells'])[0])
        return root, cell

    def save_report(self, root: dict[str, Json]) -> None:
        self.report_path.write_text(json.dumps(root), encoding='utf-8')

    def test_fail_when_archived_cli_returns_zero(self) -> None:
        # Given a complete but slower synthetic workload.
        completed = archived_report(self.root, (0.9,) * 7)
        # When the independent gate reads the archived CLI output.
        result = self.result()
        # Then process success cannot override semantic failure.
        self.assertEqual(completed.returncode, 0)
        self.assertEqual(result.verdict, 'FAIL')
        self.assertTrue(result.complete)

    def test_incomplete_when_cell_missing(self) -> None:
        # Given an explicitly required second cell with no evidence.
        expected = (CELL, 'mtp4-fp8,in=32767')
        # When both expected cells are gated.
        result = gate(self.report_path, self.sample_path, (expected, 7))
        # Then the missing cell fails closed.
        self.assertFalse(result.complete)
        self.assertEqual(result.verdict, 'FAIL')

    def test_fail_when_duplicate_sample(self) -> None:
        # Given duplicate evidence for one side and repetition.
        rows = self.rows()
        write_rows(self.sample_path, rows + [rows[0]])
        # When the gate reconciles pairs.
        result = self.result()
        # Then duplicates cannot be silently overwritten.
        self.assertFalse(result.complete)

    def test_fail_when_failed_or_unsupported_sample(self) -> None:
        for status in ('failed', 'unsupported', 'NOT RUN'):
            with self.subTest(status=status):
                # Given retained failure evidence alongside a passing report.
                rows = fixture_rows((1.1,) * 7)
                mapping(rows[0])['status'] = status
                mapping(rows[0])['valid'] = False
                write_rows(self.sample_path, rows)
                # When the sample file is gated.
                result = self.result()
                # Then the row cannot disappear from the decision.
                self.assertFalse(result.complete)

    def test_fail_when_fewer_than_seven_pairs(self) -> None:
        # Given six otherwise supported pairs.
        archived_report(self.root, (1.1,) * 6)
        # When the default seven-pair requirement applies.
        result = self.result()
        # Then the evidence is incomplete.
        self.assertFalse(result.complete)

    def test_fail_when_metric_invalid(self) -> None:
        for value in (None, float('nan'), float('inf'), 0, -1, True):
            with self.subTest(value=value):
                # Given an invalid required metric.
                rows = fixture_rows((1.1,) * 7)
                mapping(mapping(rows[0])['metrics'])['ttft_ms'] = value
                write_rows(self.sample_path, rows)
                # When input is parsed at the boundary.
                result = self.result()
                # Then invalid metrics fail closed.
                self.assertFalse(result.complete)

    def test_fail_when_ci_missing_or_unordered(self) -> None:
        for value in (None, [1.2, 1.1], [1.0, float('inf')]):
            with self.subTest(value=value):
                # Given malformed reported confidence bounds.
                root, cell = self.report_rows()
                mapping(sequence(cell['metrics'])[0])['boot_ci'] = value
                self.save_report(root)
                # When the report is gated.
                result = self.result()
                # Then confidence evidence is incomplete.
                self.assertFalse(result.complete)

    def test_fail_when_report_disagrees_with_samples(self) -> None:
        for field, value in (('pairs', 6), ('verdict', 'parity')):
            with self.subTest(field=field):
                # Given a report that contradicts its complete sample evidence.
                archived_report(self.root, (1.1,) * 7)
                root, cell = self.report_rows()
                cell[field] = value
                self.save_report(root)
                # When the independent gate reconciles counts and verdicts.
                result = self.result()
                # Then contradiction blocks completion.
                self.assertFalse(result.complete)

    def test_fail_when_metric_report_mismatch(self) -> None:
        for field, value in (('n', 6), ('ratio', 2.0), ('ours_median', 50.0), ('gating', False)):
            with self.subTest(field=field):
                # Given a mismatched metric summary.
                archived_report(self.root, (1.1,) * 7)
                root, cell = self.report_rows()
                mapping(sequence(cell['metrics'])[0])[field] = value
                self.save_report(root)
                # When the gate reconciles metric evidence.
                result = self.result()
                # Then the mismatch fails closed.
                self.assertFalse(result.complete)

    def test_fail_when_gated_metric_missing(self) -> None:
        # Given a report that omits one required metric.
        root, cell = self.report_rows()
        cell['metrics'] = sequence(cell['metrics'])[1:]
        self.save_report(root)
        # When the four-metric contract is enforced.
        result = self.result()
        # Then omitted gated metrics fail closed.
        self.assertFalse(result.complete)

    def test_fail_when_unrequested_cell_retained(self) -> None:
        # Given an extra sample outside the explicitly requested subset.
        rows = self.rows()
        extra = dict(mapping(rows[0]))
        extra['cell'] = 'mtp4-fp8,in=32767'
        write_rows(self.sample_path, rows + [extra])
        # When exact cell membership is checked.
        result = self.result()
        # Then an extra cell cannot be silently discarded.
        self.assertFalse(result.complete)

    def test_no_gain_when_only_bootstrap_supports_improvement(self) -> None:
        # Given a report with a bootstrap win but a Student-t interval crossing one.
        root, cell = self.report_rows()
        for raw in sequence(cell['metrics']):
            row = mapping(raw)
            row['t_ci'] = [0.99, 1.12]
        cell['verdict'] = 'parity'
        for raw in sequence(cell['metrics']):
            row = mapping(raw)
            row['verdict'] = 'PASS' if row['direction'] == 'higher' else 'parity'
        self.save_report(root)
        # When supported gain requires both intervals.
        result = self.result()
        # Then a single-interval win supports no improvement.
        self.assertTrue(result.complete)
        self.assertFalse(any(metric.improvement_supported for metric in result.cells[0].metrics))

    def test_complete_parity_when_ci_crosses_one(self) -> None:
        # Given a complete mixed result with a slightly worse median.
        archived_report(self.root, (0.97, 0.98, 0.99, 0.999, 1.01, 1.02, 1.03))
        # When the complete workload is gated.
        result = self.result()
        # Then parity remains complete but supports no gain.
        self.assertTrue(result.complete)
        self.assertEqual(result.verdict, 'parity')
        self.assertFalse(any(metric.improvement_supported for metric in result.cells[0].metrics))

    def test_no_gain_when_tolerance_pass(self) -> None:
        # Given a tolerance PASS whose lower bounds include regression.
        archived_report(self.root, (0.98, 0.99, 1.0, 1.0, 1.01, 1.02, 1.03))
        # When improvement is evaluated separately.
        result = self.result()
        # Then tolerance PASS is not a speedup claim.
        self.assertEqual(result.verdict, 'PASS')
        self.assertFalse(any(metric.improvement_supported for metric in result.cells[0].metrics))

    def test_gain_when_both_ci_bounds_support_improvement(self) -> None:
        # Given seven complete independently paired synthetic improvements.
        # When their archived report is gated.
        result = self.result()
        # Then every metric supports improvement within this fixture only.
        self.assertEqual(result.verdict, 'PASS')
        self.assertTrue(all(metric.improvement_supported for metric in result.cells[0].metrics))
        self.assertEqual(result.capacity_verification, 'NOT VERIFIED')

    def test_fail_when_profile_or_input_mismatch(self) -> None:
        for field, value in (('input_tokens', 512), ('kv', 'fp8'), ('mode', 'mtp4'), ('rep', 8)):
            with self.subTest(field=field):
                # Given mislabeled sample metadata.
                rows = fixture_rows((1.1,) * 7)
                mapping(rows[0])[field] = value
                write_rows(self.sample_path, rows)
                # When the requested cell contract is enforced.
                result = self.result()
                # Then metadata drift cannot certify the requested workload.
                self.assertFalse(result.complete)


def cli_proof(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=False)
    receipts: dict[str, Json] = {}
    for name, scales in (('failure', (0.9,) * 7), ('happy', (1.1,) * 7)):
        case = root / name
        case.mkdir()
        archived = archived_report(case, scales)
        command = [sys.executable, str(HERE / 'report_gate.py'), '--report', str(case / 'report.json'),
                   '--samples', str(case / 'samples.jsonl'), '--expect-cells', str(case / 'cells.txt'),
                   '--out', str(case / 'gate.json')]
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        receipts[name] = {'archived_report_rc': archived.returncode, 'gate_rc': completed.returncode,
                          'gate_command': command, 'stderr': completed.stderr}
    (root / 'exit-codes.json').write_text(json.dumps(receipts, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--cli-proof':
        cli_proof(Path(sys.argv[2]))
    else:
        unittest.main()
