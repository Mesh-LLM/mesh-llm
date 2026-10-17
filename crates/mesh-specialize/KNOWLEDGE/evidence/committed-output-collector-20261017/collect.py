# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# How to run: python3 collect.py --help
"""Validate one archived accepted-output observation without writing files."""
import sys

sys.dont_write_bytecode = True

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import ninfer
import ours
from boundary import Expectation, Source


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='engine', required=True)
    local = sub.add_parser('ours')
    local.add_argument('--report', type=Path, required=True)
    remote = sub.add_parser('ninfer')
    for flag in ('trial', 'map', 'request-log'):
        remote.add_argument('--' + flag, type=Path, required=True)
    for command in (local, remote):
        command.add_argument('--expect', type=Path, required=True)
    args = parser.parse_args()
    try:
        expectation_source = Source.read(args.expect)
        expected = Expectation.parse(expectation_source.node(), args.engine)
        if args.engine == 'ours':
            result = ours.collect(Source.read(args.report), expected)
        else:
            inputs = ninfer.Inputs(Source.read(args.trial), Source.read(args.map),
                                   Source.read(args.request_log))
            result = ninfer.collect(inputs, expected)
        output = asdict(result)
        output.update(output.pop('timing'))
        output['sources'] = [{'path': s.path, 'sha256': s.sha256}
                             for s in (*result.sources, expectation_source)]
        print(json.dumps(output, allow_nan=False, sort_keys=True))
        return 0
    except (ValueError, OSError, UnicodeError, RecursionError) as error:
        print(f'collect: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
