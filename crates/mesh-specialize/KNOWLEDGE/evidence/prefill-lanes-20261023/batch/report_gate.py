#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Usage: python3 report_gate.py --report REPORT --samples JSONL --expect-cells CELLS --out RESULT."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from report_gate_check import evaluate
from report_gate_models import EvidenceError, GateResult
from report_gate_parse import expected_cells, report, samples


def gate(report_path: Path, sample_path: Path, requirements: tuple[tuple[str, ...], int]) -> GateResult:
    names, required = requirements
    try:
        if required < 2:
            raise EvidenceError('required pairs', 'must be at least two')
        return evaluate(report(report_path), samples(sample_path), requirements)
    except (EvidenceError, OSError, UnicodeError, json.JSONDecodeError) as error:
        return GateResult('matched-semantic-gate-v1', 'FAIL', False, required, names,
                          (str(error),), ())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', required=True, type=Path)
    parser.add_argument('--samples', required=True, type=Path)
    parser.add_argument('--expect-cells', required=True, type=Path)
    parser.add_argument('--required-pairs', type=int, default=7)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    try:
        names = expected_cells(args.expect_cells)
        result = gate(args.report, args.samples, (names, args.required_pairs))
    except (EvidenceError, OSError, UnicodeError) as error:
        result = GateResult('matched-semantic-gate-v1', 'FAIL', False, args.required_pairs,
                            (), (str(error),), ())
    try:
        args.out.write_text(json.dumps(asdict(result), indent=2, allow_nan=False) + '\n', encoding='utf-8')
    except OSError as error:
        parser.exit(2, f'cannot write gate result: {error}\n')
    return 1 if result.verdict == 'FAIL' or not result.complete else 0


if __name__ == '__main__':
    raise SystemExit(main())
