# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# How to run: python3 native_request.py --help
"""Extract one admitted native-request wall observation, not a qualification."""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import ninfer
import ours
from boundary import Expectation, Observation, Source, Node, array, number, require


@dataclass(frozen=True, slots=True)
class NativeRequest:
    engine: str
    mode: str
    kv: str
    capacity: int
    prompt_tokens: int
    requested_output_tokens: int
    actual_output_tokens: int
    timing_source_boundary: str
    native_request_wall_seconds: float
    binding: str
    sources: tuple[Source, ...]
    schema: str = 'native-request-observation-v1'
    cross_engine_qualified: bool = False

    @classmethod
    def from_admitted(cls, admitted: Observation, seconds: float, boundary: str) -> NativeRequest:
        return cls(admitted.engine, admitted.mode, admitted.kv, admitted.capacity,
                   admitted.prompt_tokens, admitted.requested_output_tokens,
                   admitted.actual_output_tokens, boundary, seconds,
                   admitted.binding, admitted.sources)


def collect_ours(report: Source, expected: Expectation) -> NativeRequest:
    admitted = ours.collect(report, expected)
    repetition = Node.parse(array(report.node().get('repetitions'), 'repetitions')[0])
    seconds = number(repetition.get('native_request_wall_seconds'), 'native_request_wall_seconds')
    require(seconds > 0, 'positive native_request_wall_seconds')
    boundary = {
        'off': 'ours-session-new-through-session-release-and-context-drain',
        'mtp1': 'ours-mtp-outer-decode-call-including-allocation-and-cleanup',
        'mtp4': 'ours-mtp-outer-decode-call-including-allocation-and-cleanup',
    }[admitted.mode]
    return NativeRequest.from_admitted(admitted, seconds, boundary)


def collect_ninfer(inputs: ninfer.Inputs, expected: Expectation) -> NativeRequest:
    admitted = ninfer.collect(inputs, expected)
    _, _, done = ninfer.events(inputs.request_log, expected)
    timing = done.child('timings_seconds')
    total = number(timing.get('total'), 'timings_seconds.total')
    prepare = number(timing.get('prepare'), 'timings_seconds.prepare')
    require(total > prepare, 'total > prepare')
    return NativeRequest.from_admitted(
        admitted, total - prepare, 'ninfer-d44ab584-engine-submitted-through-total-before-final-resets')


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
            result = collect_ours(Source.read(args.report), expected)
        else:
            result = collect_ninfer(ninfer.Inputs(Source.read(args.trial), Source.read(args.map),
                                                 Source.read(args.request_log)), expected)
        output = asdict(result)
        output['sources'] = [{'path': item.path, 'sha256': item.sha256}
                             for item in (*result.sources, expectation_source)]
        print(json.dumps(output, allow_nan=False, sort_keys=True))
        return 0
    except (ValueError, OSError, UnicodeError, RecursionError) as error:
        print(f'native_request: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
