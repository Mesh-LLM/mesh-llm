# Device selection for native MTP draft proposals

2026-10-10, RTX 5090 (Carrack GPU0), Qwen3.8-27B NVFP4, BF16 KV, MTP4, 256 output tokens.

## Change

Each native MTP draft forward ended with a synchronous 256 KB download of the
131072-row proposal logits and a host scan for the first maximal row. With
`MESH_SPECIALIZE_MTP_PROPOSAL_SELECT=device` (now the default) the forward runs
`greedy_bf16_tiles`/`greedy_bf16_finish` through `resident_greedy::Selector`
and reads back one 16-byte record. Tie-breaking (first maximal row, zero signs
equal) and the nonfinite error match `first_argmax`, so the selected row is the
same. `Output::logits` is left empty; nothing in speculation reads it. The
native MTP forward trial compares logits, so its entry calls
`Model::with_host_selection()`. `host` keeps the old path as a control.

## Result

Evidence: `evidence/stream-mtp-device-proposal-20261010/` (`spec.sh`, `v4a/`).

| Prompt | host tok/s | device tok/s | Draft s | Teacher s | Verify s |
| --- | --- | --- | --- | --- | --- |
| pg19-512 | 108.67 | 111.33 (+2.4%) | 0.307 -> 0.270 | 0.316 -> 0.294 | 1.713 -> 1.716 |
| story-128 | 84.45 | 86.44 (+2.4%) | 0.394 -> 0.354 | 0.446 -> 0.419 | unchanged |

Generated tokens are identical between arms (md5 b6696b46 pg19-512, 2ccc9624
story-128), acceptance is unchanged (0.545 / 0.365) and
`verify_argmax_chain_equal` is true in every run.

## Remaining MTP cost

After this change a pg19-512 round is about 21.2 ms verify plus about 7 ms of
draft and teacher work, against NInfer's 16.1 ms per round. The draft forwards
still run M=1 on the default stream with per-op buffer allocation and a
synchronize per op, and the teacher forward for 2..4 rows loops row by row.
Moving them into the stream graph is the next lever; verify alone is still
above NInfer's whole round.
