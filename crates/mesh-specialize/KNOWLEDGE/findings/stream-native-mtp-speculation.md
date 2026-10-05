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

## Increment 2 (implementation, unqualified)

Status: GPU-run 2026-10-05, FAILS greedy equivalence and is slower than plain
decode (see "Increment 2 GPU results" below). No timing claim, no
admission (`native_mtp_admitted`, `timing_claim`, `qualified` are always false).

`xtask specialize qwen-native-mtp-stream-spec --artifact P --tokens IDS --depth 1|4
--output-tokens N --ptx P --device N --output NEW_FILE` (N in 2..=512, prompt
1..=512 tokens, BF16 KV, NInfer artifact) loads the target and the native MTP
draft on one context. It prefills the prompt once with a stream forward and
exports every prompt row's raw final residual. From that state it decodes N
tokens twice:

- Reference: on a fork of the prefilled session, N-1 ordinary M=1 stream
  forwards (default stack, decode graph if the profile selects it).
- Speculation: on the original session. The native draft prefills the shifted
  prompt (`prompt[1..] + pending`) against the target hidden (the draft applies
  the final norm itself). Each round:
  1. Draft `k = min(depth, remaining - 1)` proposals: the cached next token,
     then recursive draft steps on the draft session fed by the draft's own
     output hidden. The draft cursor is then rewound to the round base. Its
     state is K/V only, so rows past the cursor are never read.
  2. Capture the GDN snapshot and verify `[pending, d1..dk]` with one
     `forward_verify`.
  3. Accept the longest prefix where `d(i+1)` equals verify row `i`
     (`resident_speculation::longest_accepted_prefix`). The bonus token is
     verify row `a`.
  4. If `a < k`, restore GDN, rewind the cursor to the round base, and replay
     `[pending, d1..da]` (M=1 `forward` for one row, `forward_verify`
     otherwise).
  5. Teach the draft the `a + 1` accepted rows using `export_hidden(0, a + 1)`
     from the last completed target forward (the verify on full accept,
     otherwise the replay) with tokens `[d1..da, bonus]`.
  When one token is still owed, the loop runs a plain M=1 decode and does not
  teach the draft, so `speculative_draft_past` can trail the target by one.

The bonus token always comes from the verify forward. If the replay's own
selections differ, the report counts them in `replay_token_mismatches`.

Report fields:

| Field | Meaning |
|---|---|
| `reference_tokens`, `speculative_tokens` | Both start with the prefill token. |
| `tokens_equal`, `first_divergence` | `first_divergence` covers a length difference too. |
| `cursors_equal`, `reference_past`, `speculative_target_past`, `speculative_draft_past` | Final cursors; both targets should end at `prompt + N - 1`. |
| `acceptance` | `rounds`, `accepted_per_round`, `drafted`, `accepted`, `acceptance_rate` (accepted / drafted), `all_accepted_rounds`, `verify_rows`, `replay_rows`, `replay_token_mismatches`. |
| `timing` | `prefill_seconds`; `draft_prefill_seconds`; `reference_decode` and `speculative_decode`, each with `decoded_tokens` (N-1), `seconds` and `tokens_per_second`; `reference_over_speculative_seconds`; `speculative_phase_seconds` (draft, snapshot, verify, replay, teacher). |
| `round_details` | Per round: base past, proposals, verify tokens, accepted count, emitted tokens, replay rows, replay mismatches, phase seconds. |
| `profile_env`, `kv_dtype`, `stream_forward`, `device`, `identity`, `model_source`, `ptx_sha256` | Run environment and artifact identity. |
| `all_passed` | `tokens_equal && cursors_equal && replay_token_mismatches == 0`. |

The CLI keeps a failed report (no-overwrite output). It exits nonzero only
when the run errors. `tokens_equal: false` is reported with exit 0.

Known limits:

- Every native draft forward downloads full proposal logits.
- Native rows 2..4 run serially, and a prompt longer than five rows makes the
  draft prefill serial.
- Snapshot capture and restore synchronize the context.
- There is no warmup. Decode-graph (re)capture lands inside the timed decodes.
- Under the default stack, multi-row verify and replay use prefill kernels.
  Increment 1 showed tokens agree but state bytes differ from M=1, so later
  rounds can drift from the M=1 reference near logit ties. `first_divergence`
  exposes this. It is not hidden.

## Increment 2 GPU results (2026-10-05)

Trial `evidence/stream-spec-20261005/spec-20261005-a` (xtask fd2c27e7, PTX
5ab84735, default stack, 256 outputs, GPU0 exclusive, comfy restored,
ninfer-qwen38 left stopped as the user set it). All four runs completed
(exit 0) and all four fail `tokens_equal`:

| Prompt | Depth | First divergence | Accepted/drafted | Replay token mismatches | Reference tok/s | Speculative tok/s |
|---|---|---|---|---|---|---|
| story-128 | 1 | 63 | 104/151 (0.69) | 3 | 62.32 | 33.16 |
| story-128 | 4 | 29 | 150/417 (0.36) | 1 | 62.34 | 19.19 |
| pg19-512 | 1 | 26 | 118/136 (0.87) | 1 | 62.18 | 38.74 |
| pg19-512 | 4 | 26 | 181/294 (0.62) | 1 | 62.18 | 29.43 |

Reading:

- Divergence comes from the default stack picking different kernels for
  M=2..5 verify rows than for M=1 decode (increment 1 already showed state
  bytes differ while tokens matched over 5 steps). Over 256 tokens a near-tie
  flips. The replay mismatch counter confirms the verify row and the M=1
  replay disagree on a token. Under the exact profile the rollback machinery
  was bitwise, so this is arithmetic, not bookkeeping. Ninfer has the same
  property (M=5 verify kernels differ from M=1), so "accepted == greedy
  token-for-token" is only achievable with row-invariant arithmetic or by
  defining the reference as the verify-row argmax.
- Speed: verify dominates (5.9-8.8 s of 6.6-13.3 s). Each verify forward is an
  eager multi-row stream forward with a host sync; replay adds 0.3-3.8 s.
  Depth-4 acceptance on story-128 (0.36) is far below Ninfer's (149/419 there
  too, but Ninfer's verify is one graph). Draft is cheap.
- Next fixes, in order: run verify rows through the decode-row kernels or a
  graph so M=2..5 cost near one M=1 forward; replace snapshot+replay with
  Ninfer record+fold rollback; decide the equivalence definition.
