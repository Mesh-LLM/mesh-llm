#!/usr/bin/env python3
"""Check the host-loss smoke's verdict on what a caller got after its host died."""

import argparse
import importlib.util
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("host_loss_smoke", ROOT / "scripts" / "ci-host-loss-smoke.py")
SMOKE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SMOKE)


def args(require_resume: bool = False, end_within: float = 90) -> argparse.Namespace:
    return argparse.Namespace(require_resume=require_resume, end_within=end_within)


def result(**overrides) -> dict:
    # What main gives today: the stream stops after the cut, no [DONE], and the
    # connection closes once the dead host's connection times out.
    base = {"killed": "host-a", "done": False, "error_frames": 0, "finish_reasons": [],
            "numbers_before_kill": 10, "end_after_kill_s": 35.0, "last_number": 10, "resumed": False}
    base.update(overrides)
    return base


class HostLossVerdict(unittest.TestCase):
    def test_a_cut_stream_that_ends_without_done_passes(self):
        self.assertEqual(SMOKE.check(result(), args()), [])

    def test_a_stream_that_outlives_the_limit_fails(self):
        problems = SMOKE.check(result(end_after_kill_s=120.5), args(end_within=90))
        self.assertEqual(len(problems), 1)
        self.assertIn("120.5 s after the kill", problems[0])

    def test_done_after_a_cut_answer_fails(self):
        problems = SMOKE.check(result(done=True), args())
        self.assertEqual(problems, ["a cut answer ended with [DONE], so the caller sees it as complete"])

    def test_done_after_a_resumed_answer_passes(self):
        resumed = result(done=True, resumed=True, last_number=200, end_after_kill_s=12.0)
        self.assertEqual(SMOKE.check(resumed, args(require_resume=True)), [])

    def test_require_resume_fails_a_cut_answer(self):
        problems = SMOKE.check(result(), args(require_resume=True))
        self.assertEqual(problems, ["the cut answer did not continue on the surviving host"])

    def test_numbers_buffered_before_the_kill_are_not_a_resume(self):
        # The dead host's last frames arrive after the kill: more numbers, but no [DONE].
        self.assertFalse(SMOKE.resumed([1, 2, 3, 4, 5], 3, done=False))

    def test_a_gap_free_answer_that_ends_with_done_is_a_resume(self):
        self.assertTrue(SMOKE.resumed(list(range(1, 97)), 10, done=True))

    def test_a_gap_is_not_a_resume(self):
        self.assertFalse(SMOKE.resumed([1, 2, 3, 5, 6], 2, done=True))

    def test_numbers_reads_one_number_per_line(self):
        self.assertEqual(SMOKE.numbers("Sure!\n\n1  \n2\n 3\nfour\n10"), [1, 2, 3, 10])


if __name__ == "__main__":
    unittest.main()
