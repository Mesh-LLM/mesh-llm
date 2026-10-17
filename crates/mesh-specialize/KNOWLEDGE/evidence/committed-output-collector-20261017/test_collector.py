import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import ninfer
import ours
from boundary import Expectation, Invalid, Json, Node, Source, loads
from fixtures import expectation, ninfer_receipts, ours_receipt, source


def replace(root: Node, path: str, value: Json) -> None:
    parts = path.split('.')
    node = root
    for key in parts[:-1]:
        node = node.child(key)
    node.fields[parts[-1]] = value


class OursTests(unittest.TestCase):
    def test_admission_when_plain_or_speculative(self) -> None:
        for mode, groups in [('off', 6), ('mtp1', 4), ('mtp4', 3)]:
            with self.subTest(mode=mode):
                expected = Expectation.parse(expectation('ours', mode), 'ours')
                result = ours.collect(source(ours_receipt(mode).fields), expected)
                self.assertEqual((result.actual_output_tokens, result.commit_groups,
                                  result.timing.recomputed_tokens_per_second), (6, groups, 100.0))

    def test_rejection_when_receipt_binding_changes(self) -> None:
        mutations: list[tuple[str, Json]] = [
            ('schema_version', True), ('completed', False), ('repetition_count', True),
            ('speculation_mode', 'mtp1'), ('configured_capacity', 40959),
            ('prompt_tokens', 105), ('fixed_output_tokens', 5),
            ('prompt_token_ids', [2] * 106), ('model_source.source_sha256', 'c' * 64),
            ('ptx_sha256', 'c' * 64), ('execution.execution', 'legacy'),
            ('execution.speculation_mode', 'mtp4'), ('execution.stream_forward.kv_dtype', 'fp8')]
        for path, value in mutations:
            with self.subTest(path=path):
                receipt = ours_receipt()
                replace(receipt, path, value)
                with self.assertRaises(Invalid):
                    ours.collect(source(receipt.fields), Expectation.parse(expectation('ours'), 'ours'))

    def test_rejection_when_repetition_or_timing_changes(self) -> None:
        mutations: list[tuple[str, Json]] = [
            ('repetition', True), ('prefill_input_tokens', 105), ('prefill_cursor_past', 105),
            ('final_cursor_past', 110), ('generated_token_ids', [True] * 6),
            ('generated_token_ids', [-1] * 6), ('generated_token_ids', [2**32] * 6),
            ('generated_token_ids', []), ('decode_interval_count', True),
            ('committed_output_timing.contract', 'legacy'),
            ('committed_output_timing.output_tokens', 5), ('committed_output_timing.output_tokens', True),
            ('committed_output_timing.commit_groups', 5), ('committed_output_timing.tokens_per_second', 99),
            ('committed_output_timing.tokens_per_second', None),
            ('committed_output_timing.wall_seconds', -1), ('committed_output_timing.wall_seconds', 0),
            ('committed_output_timing.wall_seconds', float('nan')),
            ('committed_output_timing.wall_seconds', float('inf')),
            ('committed_output_timing.tokens_per_second', float('-inf')),
            ('committed_output_timing.wall_seconds', True), ('cursor_poisoned', True)]
        for path, value in mutations:
            with self.subTest(path=path, value=value):
                receipt = ours_receipt()
                rep = Node.parse(receipt.get('repetitions')[0])
                replace(rep, path, value)
                with self.assertRaises(Invalid):
                    ours.collect(source(receipt.fields), Expectation.parse(expectation('ours'), 'ours'))

    def test_rejection_when_control_has_no_new_contract(self) -> None:
        receipt = ours_receipt()
        Node.parse(receipt.get('repetitions')[0]).fields.pop('committed_output_timing')
        with self.assertRaises(Invalid):
            ours.collect(source(receipt.fields), Expectation.parse(expectation('ours'), 'ours'))

    def test_rejection_when_mtp_accounting_changes(self) -> None:
        mutations: list[tuple[str, Json]] = [('depth', 4), ('mode', 'mtp4'), ('rounds', 4),
            ('rounds', True), ('accepted_per_round', [1, 2, 0]), ('accepted', 3),
            ('discarded_after_stop', 1), ('verify_argmax_chain_equal', False),
            ('stopped', True), ('stop', 'unknown')]
        for key, value in mutations:
            with self.subTest(key=key):
                receipt = ours_receipt('mtp1')
                Node.parse(receipt.get('repetitions')[0]).child('speculation').fields[key] = value
                with self.assertRaises(Invalid):
                    ours.collect(source(receipt.fields), Expectation.parse(expectation('ours', 'mtp1'), 'ours'))

    def test_singleton_when_pending_eos(self) -> None:
        receipt = ours_receipt('mtp1')
        rep = Node.parse(receipt.get('repetitions')[0])
        rep.fields.update(generated_token_ids=[248046], final_cursor_past=106, decode_interval_count=0)
        rep.child('speculation').fields.update(rounds=0, accepted_per_round=[], accepted=0,
                                               stop='eos', stopped=True)
        receipt.child('execution').fields['speculation_stop'] = 'eos'
        rep.child('committed_output_timing').fields.update(output_tokens=1, commit_groups=1,
                                                          wall_seconds=0.0, tokens_per_second=None)
        result = ours.collect(source(receipt.fields), Expectation.parse(expectation('ours', 'mtp1'), 'ours'))
        self.assertFalse(result.timing.throughput_eligible)

    def test_retained_eos_when_round_discards_tail(self) -> None:
        receipt = ours_receipt('mtp4')
        rep = Node.parse(receipt.get('repetitions')[0])
        rep.fields.update(generated_token_ids=[760, 3, 248046], final_cursor_past=110)
        rep.child('speculation').fields.update(rounds=1, accepted_per_round=[3], accepted=3,
                                               stop='eos', stopped=True, discarded_after_stop=2)
        receipt.child('execution').fields['speculation_stop'] = 'eos'
        rep.child('committed_output_timing').fields.update(output_tokens=3, commit_groups=2,
                                                          wall_seconds=0.02, tokens_per_second=100.0)
        result = ours.collect(source(receipt.fields), Expectation.parse(expectation('ours', 'mtp4'), 'ours'))
        self.assertEqual(result.actual_output_tokens, 3)


class BoundaryTests(unittest.TestCase):
    def test_rejection_when_json_is_ambiguous_or_nonfinite(self) -> None:
        for raw in ['{"x":1,"x":2}', '{"x":{"y":1,"y":2}}', 'NaN', 'Infinity', '-Infinity', '1e999']:
            with self.subTest(raw=raw), self.assertRaises(Invalid):
                loads(raw)

    def test_rejection_when_expectation_is_unknown_or_unbounded(self) -> None:
        for key, value in [('mode', 'mtp2'), ('kv', 'int8'), ('other', 1), ('capacity', 40961),
                           ('capacity', 100), ('prompt_tokens', 0), ('prompt_tokens', True),
                           ('requested_output_tokens', 513), ('ptx_sha256', 'abc')]:
            expected = expectation('ours')
            expected.fields[key] = value
            with self.subTest(key=key), self.assertRaises(Invalid):
                Expectation.parse(expected, 'ours')


class NinferTests(unittest.TestCase):
    def collect(self, values: tuple[Node, list[Json], list[Json]]) -> None:
        trial, mapping, events = values
        inputs = ninfer.Inputs(source(trial.fields), source(mapping),
                               Source('log', 'a' * 64, '\n'.join(json.dumps(e) for e in events)))
        self.result = ninfer.collect(inputs, Expectation.parse(expectation('ninfer', 'mtp1'), 'ninfer'))

    def test_admission_when_matching_request_and_terminal_timings(self) -> None:
        self.collect(ninfer_receipts())
        self.assertEqual(self.result.timing.recomputed_tokens_per_second, 100.0)
        self.assertIsNone(self.result.commit_groups)

    def test_admission_when_eos_shortens_completion(self) -> None:
        values = ninfer_receipts()
        observation = values[0].child('observation')
        observation.fields['finish_reason'] = 'stop'
        observation.child('usage').fields.update(completion_tokens=1, total_tokens=107)
        observation.child('timings').fields.update(predicted_n=1, predicted_ms=0.0,
                                                   predicted_per_second=0.0)
        Node.parse(values[2][2]).child('result').fields.update(completion_tokens=1, finish_reason='stop_token')
        self.collect(values)
        self.assertFalse(self.result.timing.throughput_eligible)

    def test_admission_when_runtime_mode_matches_off_or_mtp4(self) -> None:
        for mode, backend, window in [('off', 'none', 0), ('mtp4', 'mtp', 4)]:
            trial, mapping, events = ninfer_receipts()
            Node.parse(events[0]).child('engine').fields.update(speculative_backend=backend,
                                                               speculative_draft_window=window)
            inputs = ninfer.Inputs(source(trial.fields), source(mapping),
                                   Source('log', 'a' * 64, '\n'.join(json.dumps(e) for e in events)))
            result = ninfer.collect(inputs, Expectation.parse(expectation('ninfer', mode), 'ninfer'))
            self.assertEqual(result.mode, mode)

    def test_rejection_when_supplied_id_selects_warmup(self) -> None:
        trial, mapping, events = ninfer_receipts()
        for event in events[1:]:
            Node.parse(event).child('request').fields.update(request_id=1, requested_output_tokens=3)
        expected = expectation('ninfer', 'mtp1')
        expected.fields['request_id'] = 1
        inputs = ninfer.Inputs(source(trial.fields), source(mapping),
                               Source('log', 'a' * 64, '\n'.join(json.dumps(e) for e in events)))
        with self.assertRaises(Invalid):
            ninfer.collect(inputs, Expectation.parse(expected, 'ninfer'))

    def test_rejection_when_trial_fields_change(self) -> None:
        mutations: list[tuple[str, Json]] = [('error', 'failure'), ('id', 'warmup'),
            ('request_body.max_tokens', 3), ('request_body.temperature', True),
            ('request_body.model', 'other'), ('observation.usage.completion_tokens', 5),
            ('observation.usage.prompt_tokens', 105), ('observation.timings.cache_n', True),
            ('observation.timings.predicted_n', True), ('observation.timings.predicted_ms', 0),
            ('observation.timings.predicted_ms', -1), ('observation.timings.predicted_per_second', 99),
            ('observation.finish_reason', 'stop')]
        for path, value in mutations:
            values = ninfer_receipts()
            replace(values[0], path, value)
            with self.subTest(path=path), self.assertRaises(Invalid):
                self.collect(values)

    def test_rejection_when_request_event_binding_changes(self) -> None:
        mutations: list[tuple[int, str, Json]] = [
            (0, 'engine.kv_capacity', 40959), (0, 'engine.kv_cache', 'fp8'),
            (0, 'engine.speculative_backend', 'none'), (0, 'engine.speculative_draft_window', 4),
            (1, 'request.request_id', 1), (2, 'request.request_id', True),
            (2, 'server_instance_id', 'other'), (2, 'request.requested_output_tokens', 3),
            (2, 'result.completion_tokens', 5), (2, 'result.prompt_tokens', 105),
            (2, 'request.sampling.temperature', 1.0)]
        for index, path, value in mutations:
            values = ninfer_receipts()
            replace(Node.parse(values[2][index]), path, value)
            with self.subTest(path=path), self.assertRaises(Invalid):
                self.collect(values)

    def test_rejection_when_event_or_map_is_duplicated_or_missing(self) -> None:
        for index in range(3):
            for duplicate in (True, False):
                values = ninfer_receipts()
                event = values[2].pop(index)
                if duplicate:
                    values[2].extend([event, copy.deepcopy(event)])
                with self.subTest(index=index, duplicate=duplicate), self.assertRaises(Invalid):
                    self.collect(values)
        values = ninfer_receipts()
        values[1].append(copy.deepcopy(values[1][0]))
        with self.assertRaises(Invalid):
            self.collect(values)


class CliTests(unittest.TestCase):
    def test_ninfer_cli_when_valid(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            trial, mapping, events = ninfer_receipts()
            documents = {'trial': json.dumps(trial.fields), 'map': json.dumps(mapping),
                         'request-log': '\n'.join(json.dumps(e) for e in events),
                         'expect': json.dumps(expectation('ninfer', 'mtp1').fields)}
            command = [sys.executable, str(Path(__file__).with_name('collect.py')), 'ninfer']
            for name, raw in documents.items():
                path = root / name
                path.write_text(raw)
                command.extend(['--' + name, str(path)])
            result = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)['actual_output_tokens'], 6)

    def test_cli_when_valid_and_missing_path(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            report, expected = root / 'report.json', root / 'expect.json'
            report.write_text(json.dumps(ours_receipt().fields))
            expected.write_text(json.dumps(expectation('ours').fields))
            command = [sys.executable, str(Path(__file__).with_name('collect.py')), 'ours',
                       '--report', str(report), '--expect', str(expected)]
            good = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertEqual(good.returncode, 0, good.stderr)
            self.assertEqual(json.loads(good.stdout)['recomputed_tokens_per_second'], 100.0)
            command[4] = str(root / 'missing.json')
            bad = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertEqual((bad.returncode, bad.stdout), (1, ''))


if __name__ == '__main__':
    unittest.main()
