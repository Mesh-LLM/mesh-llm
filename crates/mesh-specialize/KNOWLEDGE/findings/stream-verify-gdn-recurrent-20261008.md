# NInfer GDN recurrence for 2 to 15 rows (2026-10-08)

`gdn_recurrent_ninfer` (port of NInfer `src/ops/linear_attention/gated_delta_net/recurrent.cuh`) previously ran
only single-row decode. Verify forwards (2 rows for mtp1, 5 for mtp4) fell back to the serial `gdn_recurrent`, which
the [verify profile](stream-verify-profile-20261008.md) ranked at 2.9 ms (2 rows) and 4.3 ms (5 rows) per forward
against 0.38 ms per decode token. The kernel now loads its state tile once, loops 1 to 15 time-major rows with the
tile in registers, and stores it once, matching NInfer, which uses the recurrent kernel below `kMinTokens` (16).
`MESH_SPECIALIZE_GDN_DECODE_SCHEDULE=ninfer` (default) now applies to 1..=15 rows; `baseline` restores the serial
kernel. Same grid `[vh, 1, width/16]`, block `[32, 4, 1]`; 52 registers, no spill, no stack.

The speculation record path (`gdn_recurrent_record` on a scratch copy, `gdn_replay_state` fold) is unchanged.

xtask 940da3f9, PTX d3ae0c19. Carrack GPU0 (RTX 5090).
Evidence: [stream-verify-gdn-recurrent-20261008](../evidence/stream-verify-gdn-recurrent-20261008/).

## Correctness

| Check | Result |
| --- | --- |
| Decode tokens (story-128, pg19-512, 256 outputs) | Identical to the previous default (`c9852b0c`, `1e256368`); single-row path unchanged |
| Speculation verify chain (mtp1, mtp4, both prompts) | `verify_argmax_chain_equal` true in every repetition |
| Verify-mode score gate (`cmp-rver.json`) | PASS: NLL -0.447% overall vs control, worst domain -0.221%, tail >2 nats 0.0122%, -0.408% vs NInfer BF16 KV, two records hash-identical |
| compute-sanitizer memcheck (mtp4, graphs on) | 0 errors |
| synccheck | 0 errors with graphs off and with speculation off |
| racecheck (graphs off) | 0 hazards (0 errors, 0 warnings) |

Long-window score rows NOT RUN (scorer does not support them).

Open item: with mtp4 and the default verify/decode CUDA graphs, synccheck and racecheck runs exit 11 within a minute
(the host process dies under instrumentation, no hazard reported). The same run passes with the serial kernel
(`GDN_DECODE_SCHEDULE=baseline`), with graphs off, and without speculation; memcheck passes with graphs on. Cause
not found.

## Performance (256 outputs, medians of 2 repetitions x 2 orders)

| Mode | Prompt | Before tok/s | After tok/s | Verify s before | Verify s after |
| --- | --- | --- | --- | --- | --- |
| mtp1 | pg19-512 | 69.6 | 76.3 | 3.31 | 2.99 |
| mtp1 | story-128 | 65.2 | 70.9 | 3.54 | 3.23 |
| mtp4 | pg19-512 | 82.3 | 89.9 | 2.51 | 2.24 |
| mtp4 | story-128 | 62.4 | 68.4 | 3.26 | 2.88 |

Decode without speculation stays at 62.2-62.4 tok/s. NInfer MTP4 FP8 reaches 150-235 tok/s; the remaining verify
gaps from the profile are two-launch GDN a/b projections at small rows, per-row LM head, and 5-row attention.
