# Stream native MTP speculation, increment 1

Status: GPU-checked 2026-10-05. Rollback machinery is bitwise under a row-invariant exact profile; the default stack keeps verify tokens equal to M=1 greedy but not state bytes. No timing, no admission.

## Scope

Increment 1 adds the target-side pieces a native MTP speculative loop needs on
the eager stream path. It does not add a draft model or a decode loop.

- `StreamForward::forward_verify(tokens, session)`: one eager forward of
  `[pending, d1..dk]` (2..=5 rows), then the decode head once per row. Row `r`
  uses the same M=1 final norm, head projection and device greedy as decode,
  with the row-ID table selecting hidden row `r`, and writes record `r` at
  `greedy.result + 16r`. All rows commit. The decode graph is never used
  (it is captured for one row). FP8 KV storage is rejected.
- `greedy.result` is now a whole-forward 80-byte slot (5 records). Decode still
  writes and reads record 0, at the same offset semantics.
- `Slots::hidden_offset` and `StreamForward::export_hidden(first_row, rows)`:
  D2D copy of final-residual rows from the last completed forward. After the
  last layer `hidden` holds every row's raw final residual (before final norm).
- `GdnSnapshot::{capture, restore}`: one reused device buffer holding every
  `{prefix}.gdn.recurrent` and `{prefix}.gdn.history` region. K/V needs no
  copy because rows past the rewound cursor are never read.
- `Cursor::rewind(past)`: only backwards to `past <= committed`, never on a
  poisoned cursor.
- `ResidentState::copy_region_from_at`: restore into a named region.

Rejection sequence: snapshot GDN, verify, restore GDN, rewind to the
pre-verify position, replay `[pending, d1..da]` as one forward.

## Check

`xtask specialize qwen-stream-verify-check --artifact P --tokens IDS --depth 1|4
--ptx P --device N --output NEW_FILE` prefills the prompt, decodes the
reference with M=1 stream forwards, and for every accepted count `a` in
`0..=depth` forks the prefilled base, verifies `[pending, g1..ga, wrong..]`,
restores, rewinds, replays, and compares with the reference after `a + 1`
decodes: per-row verify tokens for rows `0..=a`, replay tokens, GDN regions
(full bytes), K/V committed rows `[0, past)`, other regions, cursor, and
exported hidden rows against an arena readback. Failing cases record the
reference top-2 BF16 logit margins. The report records every
`MESH_SPECIALIZE_*` variable and the KV dtype. Failed reports are retained.

## Open questions for the GPU run

- Multi-row (M=2..5) projection, attention and GDN schedules may not match the
  M=1 decode schedules bit for bit on the stream path. The legacy target batch
  check passed exactly; the stream path has not been measured. A mismatch in
  replayed state against M=1 references would show up as
  `gdn_state_bytes_equal` or `kv_committed_bytes_equal` false while
  `per_row_tokens_equal` may still hold.
- Snapshot copies run on the legacy stream with a context synchronize; cost is
  unmeasured.

## GPU results (2026-10-05)

Evidence: `evidence/stream-verify-20261005/`. Carrack RTX 5090, xtask
`013a0012`, PTX `5ab84735`, prompt story-128 (106 tokens), forced proposals
from the M=1 greedy reference `[9662, 383, 5068, 6451, 10404]`.

Default stack (`verify-20261005-a`, depth 1 and 4): every case had verify row
tokens equal to M=1 greedy, zero replay token mismatches, exact GDN restore
(96 regions, 153,944,064 bytes), equal hidden export, cursor and other state.
The accepted=0 case passed. Every accepted>=1 case failed only
`gdn_state_bytes_equal` and `kv_committed_bytes_equal` against the M=1
reference. Rows >= 2 run the default prefill kernels (chunked GDN, A8/A4 MMA,
prompt attention), so committed state bytes differ while tokens agree. This is
the same class as the N5 schedule difference; NInfer also verifies with
multi-row kernels.

Row-invariant exact profile (`verify-exact-20261005-b`, depth 4; FP8 exact,
vector16, NVFP4 baseline, exact attention, recurrent GDN, separate fusions,
GEMV head, no graph): `all_passed` true, every case bitwise. The snapshot,
restore, rewind and replay path is correct; the default-stack differences
come from kernel selection by row count.

Next: increment 2 speculative loop, gating accepted output against ordinary
greedy decode token-for-token under the default stack.
