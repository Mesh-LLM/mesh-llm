#!/usr/bin/env python3
"""Check the split stage-loss smoke's verdict on what a caller got after a stage died."""

import argparse
import importlib.util
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("split_stage_loss_smoke", ROOT / "scripts" / "ci-split-stage-loss-smoke.py")
SMOKE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SMOKE)


def args(end_within: float = 60, recover_within: float = 180) -> argparse.Namespace:
    return argparse.Namespace(end_within=end_within, recover_within=recover_within)


def result(**overrides) -> dict:
    # What main gives today: an error frame and [DONE] after Skippy's 30 s stage
    # reply timeout, then the coordinator serves the model locally later.
    base = {"coordinator": "worker", "killed": "seed", "done": True, "error_before_done": True,
            "error_frames": 1, "finish_reasons": [],"numbers_before_kill": 6, "end_after_kill_s": 33.06,
            "recovered": "The capital of France is Paris.", "recover_after_kill_s": 80.21,
            "recover_attempts": 12}
    base.update(overrides)
    return base


COMPLETE = "the cut answer ended as if complete (a finish reason, or [DONE] without an error before it)"


def fresh() -> dict:
    return {"done": False, "error_before_done": False, "error_frames": 0, "finish_reasons": []}


ERROR = '{"error":{"message":"timed out","code":"service_unavailable"}}'
ROLE = '{"choices":[{"index":0,"delta":{"role":"assistant"}}]}'
TOKEN = '{"choices":[{"index":0,"delta":{"content":"7"}}]}'


class SplitStageLossVerdict(unittest.TestCase):
    def test_what_main_does_today_passes(self):
        self.assertEqual(SMOKE.check(result(), args()), [])

    def test_a_stream_that_outlives_the_limit_fails(self):
        problems = SMOKE.check(result(end_after_kill_s=95.5), args(end_within=60))
        self.assertEqual(problems, ["the stream ended 95.50 s after the kill (limit 60 s)"])

    def test_a_stream_just_past_the_limit_fails_before_rounding(self):
        # 60.004 s would round to 60.0 and slip under a 60 s limit.
        problems = SMOKE.check(result(end_after_kill_s=60.004), args(end_within=60))
        self.assertEqual(problems, ["the stream ended 60.00 s after the kill (limit 60 s)"])

    def test_a_reply_just_past_the_recovery_limit_fails_before_rounding(self):
        problems = SMOKE.check(result(recover_after_kill_s=180.004), args(recover_within=180))
        self.assertEqual(problems, ["no request succeeded within 180 s of the kill"])

    def test_a_cut_stream_without_done_passes(self):
        self.assertEqual(SMOKE.check(result(done=False), args()), [])

    def test_done_without_an_error_fails(self):
        problems = SMOKE.check(result(error_frames=0, error_before_done=False), args())
        self.assertEqual(problems, [COMPLETE])

    def test_an_error_sent_after_done_still_fails(self):
        stream = fresh()
        for data in ["[DONE]", ERROR]:
            SMOKE.take(stream, data)
        self.assertEqual((stream["error_frames"], stream["error_before_done"]), (1, False))
        problems = SMOKE.check(result(**stream), args())
        self.assertEqual(problems, [COMPLETE])

    def test_an_error_then_done_passes(self):
        stream = fresh()
        for data in [ERROR, "[DONE]"]:
            SMOKE.take(stream, data)
        self.assertEqual(SMOKE.check(result(**stream), args()), [])

    def test_only_content_frames_carry_text(self):
        stream = fresh()
        self.assertEqual([SMOKE.take(stream, data) for data in [ROLE, ERROR, TOKEN, ": junk"]], ["", "", "7", ""])

    def test_a_reply_after_the_recovery_limit_fails(self):
        problems = SMOKE.check(result(recover_after_kill_s=200.4), args(recover_within=180))
        self.assertEqual(problems, ["no request succeeded within 180 s of the kill"])

    def test_a_finish_reason_after_a_cut_answer_fails(self):
        problems = SMOKE.check(result(finish_reasons=["stop"]), args())
        self.assertEqual(problems, [COMPLETE])

    def test_no_recovery_fails(self):
        problems = SMOKE.check(result(recovered=None, recover_after_kill_s=180.2), args(recover_within=180))
        self.assertEqual(problems, ["no request succeeded within 180 s of the kill"])

    def test_numbers_reads_one_number_per_line(self):
        self.assertEqual(SMOKE.numbers("Sure!\n\n1  \n2\n 3\nfour\n10"), [1, 2, 3, 10])

    def test_read_frames_keeps_an_incomplete_frame(self):
        payloads, rest = SMOKE.read_frames(b'data: {"a":1}\n\n: keepalive\n\ndata: [DONE]\n\ndata: {"b"')
        self.assertEqual(payloads, ['{"a":1}', "[DONE]"])
        self.assertEqual(rest, b'data: {"b"')


if __name__ == "__main__":
    unittest.main()
