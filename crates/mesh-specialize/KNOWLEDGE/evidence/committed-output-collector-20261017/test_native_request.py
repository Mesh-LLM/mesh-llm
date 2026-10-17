# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# How to run: PYTHONDONTWRITEBYTECODE=1 python3 -m unittest test_native_request -v
"""Native-request fixtures retain the accepted-output admission contract."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import native_request
import ninfer
import ours
from boundary import Expectation, Invalid, Json, Node, Source, array
from fixtures import expectation, ninfer_receipts, ours_receipt, source


def local_receipt(mode: str = 'off') -> Node:
    receipt = ours_receipt(mode)
    rep = Node.parse(array(receipt.get('repetitions'), 'repetitions')[0])
    rep.fields.update(native_request_wall_seconds=11.0, sequence_wall_seconds=9.0 if mode == 'off' else 11.0,
                      prefill_seconds=2.0, draft_prefill_seconds=3.0, decode_total_seconds=4.0)
    rep.child('committed_output_timing').fields.update(wall_seconds=0.030, tokens_per_second=5 / 0.030)
    return receipt


def remote_inputs(mode: str = 'mtp1') -> ninfer.Inputs:
    trial, mapping, events = ninfer_receipts()
    backend, depth = {'off': ('none', 0), 'mtp1': ('mtp', 1), 'mtp4': ('mtp', 4)}[mode]
    Node.parse(events[0]).child('engine').fields.update(speculative_backend=backend,
                                                       speculative_draft_window=depth)
    Node.parse(events[2]).fields['timings_seconds'] = dict(total=13.0, prepare=2.0,
                                                          ttft=7.0, prefill=3.0, decode=4.0)
    return ninfer.Inputs(source(trial.fields), source(mapping),
                         source_log([Node.parse(event) for event in events]))


class NativeRequestTests(unittest.TestCase):
    def test_native_seconds_when_plain_or_mtp_phases_differ(self) -> None:
        for mode in ('off', 'mtp1', 'mtp4'):
            with self.subTest(mode=mode):
                expected = Expectation.parse(expectation('ours', mode), 'ours')
                result = native_request.collect_ours(source(local_receipt(mode).fields), expected)
                self.assertEqual(result.native_request_wall_seconds, 11.0)
                self.assertEqual(result.actual_output_tokens, 6)
                self.assertFalse(result.cross_engine_qualified)

    def test_legacy_observation_when_scalar_is_added(self) -> None:
        for mode in ('off', 'mtp1', 'mtp4'):
            expected = Expectation.parse(expectation('ours', mode), 'ours')
            receipt = ours_receipt(mode)
            before = ours.collect(source(receipt.fields), expected)
            Node.parse(array(receipt.get('repetitions'), 'repetitions')[0]).fields.update(
                native_request_wall_seconds=11.0)
            after = ours.collect(source(receipt.fields), expected)
            self.assertEqual(replace(after, sources=before.sources), before)

    def test_rejection_when_native_scalar_is_missing_or_invalid(self) -> None:
        for value in (None, True, False, '11', 0, -1, float('nan'), float('inf'), float('-inf')):
            receipt = local_receipt()
            rep = Node.parse(array(receipt.get('repetitions'), 'repetitions')[0])
            if value is None:
                rep.fields.pop('native_request_wall_seconds')
            else:
                rep.fields['native_request_wall_seconds'] = value
            with self.subTest(value=value), self.assertRaises(Invalid):
                native_request.collect_ours(source(receipt.fields),
                                            Expectation.parse(expectation('ours'), 'ours'))

    def test_submitted_wall_when_ninfer_other_timings_differ(self) -> None:
        for mode in ('off', 'mtp1', 'mtp4'):
            expected = Expectation.parse(expectation('ninfer', mode), 'ninfer')
            inputs = remote_inputs(mode)
            legacy = ninfer.collect(inputs, expected)
            result = native_request.collect_ninfer(inputs, expected)
            self.assertEqual(result.native_request_wall_seconds, 11.0)
            self.assertEqual(result.actual_output_tokens, 6)
            self.assertEqual(legacy.timing.wall_seconds, 0.05)
            self.assertEqual(ninfer.collect(inputs, expected), legacy)

    def test_rejection_when_total_or_prepare_is_invalid(self) -> None:
        mutations: list[tuple[str, Json]] = [('total', 2.0), ('total', 1.0), ('total', 0),
            ('total', True), ('prepare', False), ('prepare', -1), ('total', float('inf')),
            ('prepare', float('nan')), ('prepare', None), ('total', '13')]
        for key, value in mutations:
            inputs = remote_inputs()
            events = [Node.parse(json.loads(line)) for line in inputs.request_log.raw.splitlines()]
            events[2].child('timings_seconds').fields[key] = value
            changed = replace(inputs, request_log=source_log(events))
            with self.subTest(key=key, value=value), self.assertRaises(Invalid):
                native_request.collect_ninfer(changed, Expectation.parse(expectation('ninfer', 'mtp1'), 'ninfer'))

    def test_rejection_when_request_or_event_binding_changes(self) -> None:
        for key, value in [('event', 'request_start'), ('server_instance_id', 'other')]:
            inputs = remote_inputs()
            events = [Node.parse(json.loads(line)) for line in inputs.request_log.raw.splitlines()]
            events[2].fields[key] = value
            with self.subTest(key=key), self.assertRaises(Invalid):
                native_request.collect_ninfer(replace(inputs, request_log=source_log(events)),
                    Expectation.parse(expectation('ninfer', 'mtp1'), 'ninfer'))
        inputs = remote_inputs()
        events = [Node.parse(json.loads(line)) for line in inputs.request_log.raw.splitlines()]
        events[2].child('request').fields['request_id'] = 3
        with self.assertRaises(Invalid):
            native_request.collect_ninfer(replace(inputs, request_log=source_log(events)),
                Expectation.parse(expectation('ninfer', 'mtp1'), 'ninfer'))

    def test_rejection_when_native_log_fields_are_missing(self) -> None:
        for key in ('total', 'prepare'):
            inputs = remote_inputs()
            events = [Node.parse(json.loads(line)) for line in inputs.request_log.raw.splitlines()]
            events[2].child('timings_seconds').fields.pop(key)
            with self.subTest(key=key), self.assertRaises(Invalid):
                native_request.collect_ninfer(replace(inputs, request_log=source_log(events)),
                    Expectation.parse(expectation('ninfer', 'mtp1'), 'ninfer'))

    def test_cli_when_valid_or_native_field_missing(self) -> None:
        for engine in ('ours', 'ninfer'):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                inputs = remote_inputs()
                documents = {'report': json.dumps(local_receipt().fields)} if engine == 'ours' else {
                    'trial': inputs.trial.raw, 'map': inputs.mapping.raw, 'request-log': inputs.request_log.raw}
                documents['expect'] = json.dumps(expectation(engine, 'off' if engine == 'ours' else 'mtp1').fields)
                command = [sys.executable, str(Path(__file__).with_name('native_request.py')), engine]
                for name, raw in documents.items():
                    path = root / name
                    path.write_text(raw)
                    command.extend(['--' + name, str(path)])
                result = subprocess.run(command, capture_output=True, text=True, check=False)
                self.assertEqual(result.returncode, 0, result.stderr)
                output = json.loads(result.stdout)
                self.assertEqual(output['schema'], 'native-request-observation-v1')
                self.assertEqual(output['native_request_wall_seconds'], 11.0)
                self.assertFalse(output['cross_engine_qualified'])
                self.assertEqual({item['sha256'] for item in output['sources']},
                                 {hashlib.sha256(raw.encode()).hexdigest() for raw in documents.values()})
                self.assertTrue(all(set(item) == {'path', 'sha256'} for item in output['sources']))
                if engine == 'ours':
                    (root / 'report').write_text(json.dumps(ours_receipt().fields))
                    bad = subprocess.run(command, capture_output=True, text=True, check=False)
                    self.assertEqual((bad.returncode, bad.stdout), (1, ''))


def source_log(events: list[Node]) -> Source:
    raw = '\n'.join(json.dumps(event.fields) for event in events)
    return Source('log', hashlib.sha256(raw.encode()).hexdigest(), raw)


if __name__ == '__main__':
    unittest.main()
