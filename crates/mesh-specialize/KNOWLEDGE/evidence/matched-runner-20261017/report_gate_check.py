"""Reconcile complete paired samples with the archived report's verdict rules."""
from __future__ import annotations

import math
import statistics

from report_gate_models import Cell, CellResult, GateResult, METRICS, Metric, MetricResult, Sample, Verdict
from report_gate_parse import cell_profile


def combined(verdicts: tuple[Verdict, ...]) -> Verdict:
    if 'FAIL' in verdicts:
        return 'FAIL'
    if 'parity' in verdicts:
        return 'parity'
    return 'PASS'


def metric_verdict(row: Metric) -> Verdict:
    lower = min(row.boot_ci[0], row.t_ci[0])
    upper = max(row.boot_ci[1], row.t_ci[1])
    if row.direction == 'higher':
        goodness, low, high = row.ratio, lower, upper
    else:
        goodness, low, high = 1 / row.ratio, 1 / upper, 1 / lower
    if goodness >= 1 and low >= 0.97:
        return 'PASS'
    return 'FAIL' if high < 1 else 'parity'


def check_metric(row: Metric, pairs: tuple[tuple[Sample, Sample], ...]) -> tuple[str, ...]:
    errors: list[str] = []
    index = METRICS.index(row.name)
    direction = 'higher' if row.name == 'decode_tok_s' else 'lower'
    if row.direction != direction or not row.gating:
        errors.append(f'{row.name}: direction/gating mismatch')
    if row.n != len(pairs):
        errors.append(f'{row.name}: n mismatch')
    if pairs:
        ours = [pair[0].metrics[index] for pair in pairs]
        ninfer = [pair[1].metrics[index] for pair in pairs]
        expected = (statistics.median(ours), statistics.median(ninfer),
                    statistics.median(left / right for left, right in zip(ours, ninfer)))
        actual = (row.ours_median, row.ninfer_median, row.ratio)
        if not all(math.isclose(left, right, rel_tol=1e-12) for left, right in zip(expected, actual)):
            errors.append(f'{row.name}: sample/report median or ratio mismatch')
    if row.verdict != metric_verdict(row):
        errors.append(f'{row.name}: verdict disagrees with reported union CI')
    return tuple(errors)


def check_cell(cell: Cell, rows: tuple[Sample, ...], required: int) -> CellResult:
    errors: list[str] = []
    kv, mode, count = cell_profile(cell.name)
    by_key: dict[tuple[str, int], Sample] = {}
    for sample in rows:
        key = sample.side, sample.rep
        if key in by_key:
            errors.append(f'duplicate sample {key}')
        by_key[key] = sample
        if sample.side not in ('ours', 'ninfer') or sample.rep not in range(1, required + 1):
            errors.append(f'unexpected side/rep {key}')
        if (sample.kv, sample.mode, sample.input_tokens) != (kv, mode, count):
            errors.append(f'profile/input mismatch {key}')
        if sample.status != 'ok' or not sample.valid or sample.reasons:
            errors.append(f'{key}: {sample.status}, valid={sample.valid}, reasons={sample.reasons}')
    expected = {(side, rep) for rep in range(1, required + 1) for side in ('ours', 'ninfer')}
    if set(by_key) != expected or len(rows) != required * 2:
        errors.append('incomplete or extra paired evidence')
    pairs = tuple((by_key['ours', rep], by_key['ninfer', rep])
                  for rep in range(1, required + 1)
                  if ('ours', rep) in by_key and ('ninfer', rep) in by_key
                  and by_key['ours', rep].metrics and by_key['ninfer', rep].metrics)
    if cell.pairs != len(pairs) or cell.pairs != required:
        errors.append('report/sample pair count mismatch')
    if cell.excluded:
        errors.append(f'report excluded samples: {cell.excluded}')
    names = tuple(row.name for row in cell.metrics)
    if len(names) != len(METRICS) or set(names) != set(METRICS):
        errors.append('missing or duplicate gated metrics')
    for row in cell.metrics:
        errors.extend(check_metric(row, pairs))
    calculated = combined(tuple(row.verdict for row in cell.metrics))
    if calculated != cell.verdict:
        errors.append('cell verdict disagrees with gated metrics')
    complete = not errors
    results = tuple(MetricResult(row.name, row.verdict,
                                complete and (min(row.boot_ci[0], row.t_ci[0]) > 1
                                              if row.direction == 'higher'
                                              else max(row.boot_ci[1], row.t_ci[1]) < 1))
                    for row in cell.metrics)
    return CellResult(cell.name, cell.verdict if complete else 'FAIL', complete, tuple(errors), results)


def evaluate(cells: tuple[Cell, ...], samples: tuple[Sample, ...], requirements: tuple[tuple[str, ...], int]) -> GateResult:
    expected, required = requirements
    errors: list[str] = []
    names = tuple(cell.name for cell in cells)
    if set(names) != set(expected) or len(names) != len(expected):
        errors.append('report cells differ from exact expected cells')
    if set(row.cell for row in samples) != set(expected):
        errors.append('sample cells differ from exact expected cells')
    results = tuple(check_cell(cell, tuple(row for row in samples if row.cell == cell.name), required)
                    for cell in cells if cell.name in expected)
    complete = not errors and all(cell.complete for cell in results)
    overall = combined(tuple(cell.verdict for cell in results)) if complete else 'FAIL'
    return GateResult('matched-semantic-gate-v1', overall, complete, required, expected,
                      tuple(errors), results)
