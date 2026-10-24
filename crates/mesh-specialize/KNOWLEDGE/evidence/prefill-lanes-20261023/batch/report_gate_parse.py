"""Parse external JSON once into the gate's immutable contracts."""
from __future__ import annotations

import json
import math
import re
from typing import Final
from pathlib import Path

from report_gate_models import Cell, EvidenceError, Json, METRICS, Metric, Sample, Verdict

ALLOWED_METRICS: Final = frozenset((
    'target_prefill_ms', 'ttft_ms', 'decode_tok_s', 'full_request_ms',
    'draft_prefill_ms', 'mtp_round_ms', 'peak_mem_mib', 'graph_captures',
    'graph_replays', 'alloc_count', 'transfer_count', 'sync_count',
))


def mapping(value: Json) -> dict[str, Json]:
    match value:
        case dict() as fields:
            return fields
        case _:
            raise EvidenceError('JSON', 'expected mapping')


def sequence(value: Json) -> list[Json]:
    match value:
        case list() as values:
            return values
        case _:
            raise EvidenceError('JSON', 'expected array')


def text(value: Json) -> str:
    match value:
        case str() as result:
            return result
        case _:
            raise EvidenceError('JSON', 'expected string')


def integer(value: Json) -> int:
    match value:
        case bool():
            raise EvidenceError('JSON', 'boolean is not an integer')
        case int() as result:
            return result
        case _:
            raise EvidenceError('JSON', 'expected integer')


def boolean(value: Json) -> bool:
    match value:
        case bool() as result:
            return result
        case _:
            raise EvidenceError('JSON', 'expected boolean')


def positive(value: Json) -> float:
    match value:
        case bool():
            raise EvidenceError('metric', 'boolean is not a number')
        case int() | float():
            try:
                result = float(value)
            except OverflowError as error:
                raise EvidenceError('metric', 'number out of range') from error
            if math.isfinite(result) and result > 0:
                return result
            raise EvidenceError('metric', 'expected finite positive number')
        case _:
            raise EvidenceError('metric', 'missing or nonnumeric value')


def interval(value: Json) -> tuple[float, float]:
    values = sequence(value)
    if len(values) != 2:
        raise EvidenceError('CI', 'expected two bounds')
    lower, upper = positive(values[0]), positive(values[1])
    if lower > upper:
        raise EvidenceError('CI', 'unordered bounds')
    return lower, upper


def verdict(value: Json) -> Verdict:
    match value:
        case 'PASS':
            return 'PASS'
        case 'FAIL':
            return 'FAIL'
        case 'parity':
            return 'parity'
        case _:
            raise EvidenceError('verdict', 'unknown verdict')


def unique_fields(pairs: list[tuple[str, Json]]) -> dict[str, Json]:
    fields: dict[str, Json] = {}
    for key, value in pairs:
        if key in fields:
            raise EvidenceError('JSON', f'duplicate key {key}')
        fields[key] = value
    return fields


def decode(source: str) -> Json:
    result: Json = json.loads(source, object_pairs_hook=unique_fields)
    return result


def cell_profile(name: str) -> tuple[str, str, int]:
    matched = re.fullmatch(r'(mtp[014]-(?:bf16|fp8)|fastest),in=([1-9][0-9]*)', name)
    if matched is None:
        raise EvidenceError('cell', f'invalid expected cell {name}')
    config, count = matched.groups()
    if config == 'fastest':
        return 'fastest', 'fastest', int(count)
    mode, kv = config.split('-')
    return kv, mode, int(count)


def expected_cells(path: Path) -> tuple[str, ...]:
    names = tuple(path.read_text(encoding='utf-8').split())
    if not names or len(set(names)) != len(names):
        raise EvidenceError('expected cells', 'empty or duplicate names')
    for name in names:
        cell_profile(name)
    return names


def samples(path: Path) -> tuple[Sample, ...]:
    rows: list[Sample] = []
    for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = mapping(decode(line))
            if text(row.get('schema')) != 'matched-sample-v1':
                raise EvidenceError('sample', 'unknown schema')
            status, valid = text(row.get('status')), boolean(row.get('valid'))
            metrics = mapping(row.get('metrics'))
            values = tuple(positive(metrics.get(name)) for name in METRICS) if status == 'ok' and valid else ()
            rows.append(Sample(text(row.get('cell')), text(row.get('side')),
                               integer(row.get('rep')), text(row.get('kv')),
                               text(row.get('mode')), integer(row.get('input_tokens')),
                               status, valid, tuple(text(reason) for reason in sequence(row.get('reasons'))), values))
        except EvidenceError as error:
            raise EvidenceError(f'sample line {number}', str(error)) from error
    return tuple(rows)


def metric(value: Json) -> Metric:
    row = mapping(value)
    return Metric(text(row.get('metric')), text(row.get('direction')),
                  boolean(row.get('gating')), integer(row.get('n')),
                  positive(row.get('ours_median')), positive(row.get('ninfer_median')),
                  positive(row.get('ratio')), interval(row.get('boot_ci')),
                  interval(row.get('t_ci')), verdict(row.get('verdict')))


def report(path: Path) -> tuple[Cell, ...]:
    root = mapping(decode(path.read_text(encoding='utf-8')))
    if text(root.get('schema')) != 'matched-report-v1' or positive(root.get('tolerance')) != 0.03:
        raise EvidenceError('report', 'schema or tolerance mismatch')
    bootstrap = mapping(root.get('bootstrap'))
    if integer(bootstrap.get('resamples')) != 10000 or integer(bootstrap.get('seed')) != 1393:
        raise EvidenceError('report', 'bootstrap contract mismatch')
    cells: list[Cell] = []
    for value in sequence(root.get('cells')):
        row = mapping(value)
        metrics: list[Metric] = []
        seen: set[str] = set()
        for raw in sequence(row.get('metrics')):
            fields = mapping(raw)
            name = text(fields.get('metric'))
            gating = boolean(fields.get('gating'))
            if name not in ALLOWED_METRICS:
                raise EvidenceError('report', f'unknown metric {name}')
            if name in seen:
                raise EvidenceError('report', f'duplicate metric {name}')
            seen.add(name)
            if name in METRICS:
                metrics.append(metric(raw))
            elif gating:
                raise EvidenceError('report', f'informational metric claims gating: {name}')
        cells.append(Cell(text(row.get('cell')), integer(row.get('pairs')),
                          tuple(text(reason) for reason in sequence(row.get('excluded'))),
                          tuple(metrics), verdict(row.get('verdict'))))
    return tuple(cells)
