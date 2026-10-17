import json
import unittest

import ninfer
import ours
from boundary import Expectation, Invalid, Json, Node, Observation, Source, array
from fixtures import expectation, ninfer_receipts, ours_receipt, source


def admit(values: tuple[Node, list[Json], list[Json]], kv: str = 'bf16') -> Observation:
    trial, mapping, events = values
    expected = expectation('ninfer', 'mtp1')
    expected.fields['kv'] = kv
    inputs = ninfer.Inputs(source(trial.fields), source(mapping),
                           Source('log', 'a' * 64, '\n'.join(json.dumps(e) for e in events)))
    return ninfer.collect(inputs, Expectation.parse(expected, 'ninfer'))


def choice(delta: Json, finish: Json = None) -> Json:
    return dict(data=dict(model='qwen3.8-27b', choices=[dict(index=0, delta=delta,
                                                          finish_reason=finish)]))


def sampling_values(key: str, supplied: Json, logged: Json) -> tuple[Node, list[Json], list[Json]]:
    values = ninfer_receipts()
    values[0].child('request_body').fields[key] = supplied
    Node.parse(values[1][0]).child('request_body').fields[key] = supplied
    for event in values[2][1:]:
        Node.parse(event).child('request').child('sampling').fields[key] = logged
    return values


class PlainSchemaTests(unittest.TestCase):
    def test_admission_when_plain_omits_nested_mode(self) -> None:
        receipt = ours_receipt()
        self.assertNotIn('speculation_mode', receipt.child('execution').fields)
        result = ours.collect(source(receipt.fields), Expectation.parse(expectation('ours'), 'ours'))
        self.assertEqual(result.actual_output_tokens, 6)

    def test_admission_when_plain_explicitly_reports_off(self) -> None:
        receipt = ours_receipt()
        receipt.child('execution').fields['speculation_mode'] = 'off'
        result = ours.collect(source(receipt.fields), Expectation.parse(expectation('ours'), 'ours'))
        self.assertEqual(result.mode, 'off')

    def test_rejection_when_mtp_omits_nested_mode(self) -> None:
        for mode in ('mtp1', 'mtp4'):
            receipt = ours_receipt(mode)
            receipt.child('execution').fields.pop('speculation_mode')
            with self.subTest(mode=mode), self.assertRaises(Invalid):
                ours.collect(source(receipt.fields), Expectation.parse(expectation('ours', mode), 'ours'))


class StorageTests(unittest.TestCase):
    def test_admission_when_pinned_storage_matches_semantic_kv(self) -> None:
        for storage, kv in [('bf16', 'bf16'), ('fp8-e4m3-row256', 'fp8')]:
            values = ninfer_receipts()
            Node.parse(values[2][0]).child('engine').fields['kv_cache'] = storage
            with self.subTest(storage=storage):
                self.assertEqual(admit(values, kv).kv, kv)

    def test_rejection_when_storage_is_unknown_or_mismatched(self) -> None:
        for storage, kv in [('fp8', 'fp8'), ('unknown', 'bf16'), ('int8-group64', 'bf16'),
                            ('bf16', 'fp8'), ('fp8-e4m3-row256', 'bf16')]:
            values = ninfer_receipts()
            Node.parse(values[2][0]).child('engine').fields['kv_cache'] = storage
            with self.subTest(storage=storage, kv=kv), self.assertRaises(Invalid):
                admit(values, kv)


class TerminalTests(unittest.TestCase):
    def test_admission_when_finish_precedes_usage_timing(self) -> None:
        values = ninfer_receipts()
        records = array(values[0].child('observation').get('records'), 'records')
        records[:0] = [choice(dict(content='last')), choice({}, 'length')]
        result = admit(values)
        self.assertEqual(result.actual_output_tokens, 6)

    def test_admission_when_finish_and_timing_share_record(self) -> None:
        values = ninfer_receipts()
        records = array(values[0].child('observation').get('records'), 'records')
        Node.parse(records[0]).child('data').fields['choices'] = [dict(delta={}, finish_reason='length')]
        self.assertEqual(admit(values).actual_output_tokens, 6)

    def test_admission_when_matching_finish_follows_timing_without_output(self) -> None:
        values = ninfer_receipts()
        records = array(values[0].child('observation').get('records'), 'records')
        records.append(choice({}, 'length'))
        self.assertEqual(admit(values).actual_output_tokens, 6)

    def test_rejection_when_output_follows_terminal_timing(self) -> None:
        for delta in [dict(content='more'), dict(reasoning_content='more'),
                      dict(tool_calls=[dict(index=0)])]:
            values = ninfer_receipts()
            records = array(values[0].child('observation').get('records'), 'records')
            records.append(choice(delta))
            with self.subTest(delta=delta), self.assertRaises(Invalid):
                admit(values)

    def test_rejection_when_finish_contradicts_observation(self) -> None:
        for before in (True, False):
            values = ninfer_receipts()
            records = array(values[0].child('observation').get('records'), 'records')
            records.insert(0 if before else len(records), choice({}, 'stop'))
            with self.subTest(before=before), self.assertRaises(Invalid):
                admit(values)


class SamplingTests(unittest.TestCase):
    def test_admission_when_optional_float_matches_binary32(self) -> None:
        for key, supplied, logged in [('top_p', 0.8, 0.800000011920929),
                                      ('min_p', 0.1, 0.10000000149011612),
                                      ('top_p', 0, 0.0), ('min_p', 1, 1.0)]:
            with self.subTest(key=key, supplied=supplied):
                self.assertEqual(admit(sampling_values(key, supplied, logged)).actual_output_tokens, 6)

    def test_rejection_when_optional_float_is_invalid_or_mismatched(self) -> None:
        for key in ('top_p', 'min_p'):
            for supplied, logged in [(0.8, 0.8), (0.8, 0.8000000715255737),
                                      (True, 1.0), (0.5, True), (-0.1, 0.0),
                                      (1.000000001, 1.0), (0.5, -0.1), (0.5, 1.1),
                                      (float('nan'), 0.0), (0.5, float('inf'))]:
                with self.subTest(key=key, supplied=supplied, logged=logged), self.assertRaises(Invalid):
                    admit(sampling_values(key, supplied, logged))

    def test_top_k_remains_exact_integer(self) -> None:
        self.assertEqual(admit(sampling_values('top_k', 20, 20)).actual_output_tokens, 6)
        for supplied, logged in [(20, 19), (20.0, 20), (20, 20.0), (True, 1), (1, True)]:
            with self.subTest(supplied=supplied, logged=logged), self.assertRaises(Invalid):
                admit(sampling_values('top_k', supplied, logged))
