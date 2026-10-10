# MTP teacher rows skip the proposal head

Date: 2026-10-10. Commit 144ba03fb.

The teacher forward feeds 2..=4 accepted rows to the native MTP draft. Those
widths go through `execution::forward_serial`, which ran the whole draft block
and the Q4 proposal head (131,072 shortlist rows) for every row, then kept only
the last row's proposal. Earlier rows now run `execution::run_hidden` (attention
and feed-forward only); the last row still runs `run_rows`. Hidden rows and the
returned proposal are unchanged, so the change is bit-identical by construction.
No schedule switch: nothing about the arithmetic changes.

## Result

Carrack RTX 5090 GPU0, MTP4, 256 output tokens, defaults (device proposal
selection on). Evidence: `evidence/stream-mtp-teacher-head-skip-20261010/`.

| Prompt | Before (device select) | After | Tokens | Chain equal |
| --- | --- | --- | --- | --- |
| pg19-512 | 111.33 tok/s | 113.67 | b6696b46 (same) | true |
| story-128 | 86.44 | 88.34 | 2ccc9624 (same) | true |

Teacher phase time: pg19-512 0.294 -> 0.252 s over 81 rounds, story-128
0.419 -> 0.362 s over 104 rounds. Verify time is unchanged (1.715 / 2.155 s), and
acceptance is unchanged (0.545 / 0.365).

NInfer d44ab584 MTP4 stays at 195.9 / 150.0 tok/s. Verify alone costs about
21 ms per round here against NInfer's ~16 ms for the whole round.
