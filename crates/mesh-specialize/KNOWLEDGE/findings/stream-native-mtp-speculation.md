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

## Increment 3 (record+fold rollback)

Status: built and GPU-run 2026-10-05; results in "Increment 3 GPU results"
below. No admission.

### Design

Snapshot+restore+replay is replaced by NInfer's record+fold. The default loop
now never re-runs target rows after a partial accept.

- `StreamForward::enable_gdn_record` allocates one device buffer
  (`stream_forward/gdn_record.rs`). Per GDN layer it holds the pre-verify
  recurrent state and conv history, the per-row Q-normalized key `[5, kh, w]`
  f32, decay `[5, vh]` f32, raw projected QKV `[5, channels]` BF16 (the conv
  input; this is what the history is rebuilt from) and the update deltas
  `[5, vh, w]` f32. One shared scratch (state copy, BF16 out, f32 raw) is reused
  by every layer.
- `forward_verify_recorded` is `forward_verify` plus, in each GDN layer, stream
  copies of the pre-state/history and key/decay/QKV, a copy of the pre-state to
  scratch, and one `gdn_recurrent_record` launch over the scratch copy. The
  layer's own recurrence (chunked or serial) still runs unchanged on the
  persistent state, so verify tokens and the committed verify state are the same
  as without recording. The decode graph is never used for verify.
- `fold_gdn(session, a+1)`: per GDN layer, copy pre-state to the persistent
  recurrent region, `gdn_replay_state` over the first `a+1` rows, and rebuild
  the 3-row conv history as the last three rows of `[old(3), qkv(a+1)]`. Then
  `Cursor::rewind(base + a + 1)`. K/V rows past the cursor are never read.
  `plan_fold` rejects a missing record, a different session, rows outside
  `1..=recorded`, and a moved cursor. Any other forward clears the record.
- Full accept (`a == k`) keeps the verify state; no fold.
- The draft teacher still reads `export_hidden(0, a+1)` from the verify forward
  (rows are causal, and fold does not touch `hidden`).
- The snapshot module is kept only for the `qwen-stream-verify-check` comparison
  path; the speculative loop does not use it.

### Report (speculative loop)

`rollback: "fold"`, `increment: 3`. Gated: `verify_argmax_chain_equal` (every
accepted proposal equals its verify row and the bonus equals verify row `a`) and
`cursors_equal`; `all_passed` is their conjunction. Reported only:
`tokens_equal_to_greedy` / `tokens_equal`, `first_divergence_from_greedy`.
Acceptance now carries `fold_rows` and `verify_chain_mismatched_rounds`;
`replay_rows` and `replay_token_mismatches` are gone. Phase seconds are
`draft, verify, fold, teacher`; `timing.gdn_record_bytes` is the record size.

### Fold equivalence check

`qwen-stream-verify-check` runs, per accepted count, a `fold` case: recorded
verify of the same input on a fork, fold `a+1` rows, and compare with a fork that
ran a fresh forward of exactly `[pending, g1..ga]` (M=1 for one row, otherwise
`forward_verify`). GDN, committed K/V, other regions and cursor must be bytewise
equal. It is part of each case's `passed`. Meaningful only under the
row-invariant exact profile used in `vrun-exact.sh`
(`GDN_PREFILL_SCHEDULE=recurrent`).

### Numerics

- Record and replay reuse the existing explicit `mul/add/sub.rn.f32` kernels in
  `gdn_replay.rs` with the `gdn_recurrent` operation order, so under the serial
  recurrence the folded state is expected to be bitwise equal to the state a
  fresh forward of the accepted rows leaves. Expected, not measured.
- Under the default chunked prefill GDN, the verify forward's state is a
  matrix-form reassociation and is not bit-identical to the serial recurrence.
  The folded state is the serial one, so folded state bytes differ from what the
  default verify forward would have left for the same rows. Defining
  correctness as the verify-row argmax chain (user decision) accepts this.
- Conv history uses raw projected QKV copies: exact data movement.
- Deltas come from the unmodified (pre-conv-SiLU consumed) `g.conv[1]` values
  and gate outputs of the actual verify forward.

### Unverified

Compilation; the fold check on GPU; tokens/s versus increment 2; that the record
launch and per-layer copies cost less than the replay forward they replace
(about 48 GDN layers x 7 stream copies and one launch per verify); the
nonfinite-input contract of the replay kernels (host validation of finite deltas
is not added on this path); behavior with `GDN_FUSION_SCHEDULE=ninfer` (fused
paths are M=1 only and verify rows are >=2, so they should not apply).

### CLI

    xtask specialize qwen-native-mtp-stream-spec --artifact P --tokens IDS --depth 1|4 --output-tokens N --ptx P --device N --output NEW_FILE
    xtask specialize qwen-stream-verify-check --artifact P --tokens IDS --depth 4 --ptx P --device N --output NEW_FILE

Run the check with the `vrun-exact.sh` environment for the bitwise fold gate.

## Increment 3 GPU results (2026-10-05)

Build: xtask `260f2a31`, PTX `5ab84735` (no new PTX), Carrack native tests
825+27 pass. Evidence: `evidence/stream-fold-20261005/`.

Exact row-invariant profile (`verify-fold-exact-20261005-c`, story-128,
depth 4): fold after every accept count 0-4 is byte-equal to a fresh forward of
the accepted rows (GDN, KV, other state, cursor). Record buffers 170,102,784 B.

Default stack (`spec-fold-20261005-b`, 256 outputs). Correctness follows the
NInfer definition: accepted tokens equal the verify forward's own argmax chain.

| Prompt | Depth | Chain equal | Greedy divergence | Accepted / drafted | Plain tok/s | Speculative tok/s |
|---|---|---|---|---|---|---|
| story-128 | 1 | yes | 8 | 110/144 (0.76) | 62.32 | 36.60 |
| story-128 | 4 | yes | 8 | 147/430 (0.34) | 62.33 | 24.82 |
| pg19-512 | 1 | yes | 14 | 116/138 (0.84) | 62.17 | 38.19 |
| pg19-512 | 4 | yes | 114 | 178/305 (0.58) | 62.18 | 35.13 |

Fold removed the replay forwards and the token mismatches. Speculation is
still 39-60% slower than plain decode because each multi-row verify forward
costs far more than one M=1 forward, and draft depth 4 acceptance is low.
Next: make M=2..5 verify close to one decode forward (decode-row kernels in a
graph), then score the speculative outputs under the quality gate.

## Increment 4 host (implementation, unqualified)

Status: written 2026-10-06, not compiled or GPU-run by the author. Describes
the change only; no results.

### Per-round host work removed

Target selections already came from the device greedy records (`greedy.result`,
16 bytes per verify row); the target path downloads no logits. The removable
host work was elsewhere:

| Per round | Increment 3 | Increment 4 |
|---|---|---|
| Verify | token HtoD, eager enqueue of every launch, 1 stream synchronize, rows x 16 B DtoH | same transfers; one `cuGraphLaunch` when the verify graph is on |
| Fold (partial accept) | enqueue + 1 stream synchronize | enqueue only (`fold_gdn_enqueued`) |
| Teacher hidden | `cuMemAlloc` + synchronous `cuMemcpyDtoD` + 1 context synchronize + free (`export_hidden`) | none: reads a persistent per-prefix export written inside the verify submission |
| Draft | unchanged | unchanged (native MTP still downloads 131,072 BF16 proposal logits per forward and synchronizes internally) |

So a partial-accept round drops two host synchronizes plus an allocation and a
synchronous copy, and a full-accept round drops one synchronize plus the
allocation and copy. The deferred fold is stream-ordered before the next target
forward (all target work uses one nonblocking stream). The draft's own context
synchronizes also wait for it, so the overlap is bounded by the draft's first
synchronize. `speculate` drains the stream after the loop on success and on
error, so a pending fold never outlives the session and its time is inside the
timed decode. `fold` phase seconds are now enqueue time.

`VerifyExport` (`verify.rs`): five owned buffers, `[r + 1, hidden]` BF16 for
`r` in `0..5`. A recorded verify enqueues `rows` stream DtoD copies of
`hidden[0..=r]` after its head (eager and graph). `verify_hidden(rows)` returns
the prefix buffer and is valid until the next forward. The fold writes neither
`hidden` nor the export.

### Verify graph

`MESH_SPECIALIZE_VERIFY_GRAPH=auto|off|on` (`verify_graph.rs`, absent = auto).
Auto and on admit exact or split-decode attention with BF16 KV, like the decode
graph. Auto falls back to eager otherwise; on errors at construction. Rows == 1
and the decode graph are untouched.

- Keys: one executable per verify row count 2..=5 and per recording flag
  (8 keys). Recording changes the launch sequence (record copies, record kernel,
  export copies), so it is part of the key.
- Ingress: a 24-byte device buffer `[token x5 | past]` uploaded on the stream
  before each launch. The graph copies `rows x 4` bytes into the arena token
  slot. Prepare, append and exact attention use the existing `_position` entries,
  which call the same shared bodies and index rows generically. The split
  partial uses the existing `attention_split_bf16_position` entry, which has the
  same dispatch as `attention_split_bf16`. The split plan already uses the
  session capacity as `max_length`, so grids and workspace stride are the same
  for every past, eager or captured. No device kernel changed.
- Capture happens at past 0 with base RoPE tables, after a stream synchronize,
  via `enqueue_body`, `enqueue_head(EveryRow)` and `enqueue_verify_export`.
  Arithmetic is the eager sequence, with only the position variants swapped.
- Binding per key: session state address, state extent and capacity. Same
  binding: replay. New session: re-capture and `cuGraphExecUpdate` in place,
  re-instantiating if CUDA rejects it (`install_executable`, shared with the
  decode graph). `enable_gdn_record` drains the stream and destroys every verify
  executable, because recorded keys capture the record and export addresses.
- Report: `stream_forward.verify_graph` and top-level `verify_graph` in the
  speculation report. Fields: captures, replays, updates, update fallbacks,
  instantiations, launches, `launches_by_rows`. Spec report is `increment: 4`
  with `timing.host_per_round`.

### Risks and unverified

- Not compiled here. Not run on GPU: graph capture of rows 2..=5, update
  behavior, bitwise equality of graph versus eager verify, and tokens/s.
- The `_position` prepare/append/attention device docs state `rows == 1`. The
  bodies take `rows` generically and the eager grids are reused, but the
  documented device contract is narrower than this use. A GPU equality check of
  graph versus eager verify (`MESH_SPECIALIZE_VERIFY_GRAPH=off` versus default,
  `verify_argmax_chain_equal` plus state digests) is the gate before trusting it.
- Selection counters in `functions.rs`/`verify_schedule.rs` (`*_selected`)
  increment at enqueue time, so under replay they count captures, not forwards.
- `qwen-stream-verify-check` unrecorded verifies also take the graph by default.
  Set `MESH_SPECIALIZE_VERIFY_GRAPH=off` to reproduce increment 3 behavior.

## Increment 4 host GPU results (2026-10-05)

Evidence: `evidence/stream-verify-graph-20261005`. Verify graph replay (`MESH_SPECIALIZE_VERIFY_GRAPH`, default `auto`) and the unsynchronized fold give identical speculative tokens with the graph off (trial h) and on (trial i). Speculative decode, off then auto, in tok/s: story-128 d1 66.11 / 66.51, d4 58.71 / 58.86; pg19-512 d1 73.02 / 73.48, d4 88.31 / 88.52. Verify-graph replays in trial i were 150, 115, 135 and 76. The gain is 0.2-0.6%.

Exact-profile `qwen-stream-verify-check` failed in trials f (graph on) and g (graph off): folded GDN and KV state differed from the M=1 reference. The exact env did not override the new small-T verify default, so those differences came from verify-row arithmetic. With `MESH_SPECIALIZE_VERIFY_SCHEDULE=baseline` added, trials j (graph on) and k (graph off) pass bit for bit. The exact check script must pin the verify schedule.

## Bench wiring (2026-10-05)

Status: built and GPU-run 2026-10-06 (trial `perf-spec-20261005-aa`, evidence
`evidence/stream-spec-bench-20261005/`, xtask c60d3e20, PTX 0cd1f4ca). Opt-in;
`off` stays the default.

`MESH_SPECIALIZE_SPECULATION=off|mtp1|mtp4` (absent = `off`) selects the decode
path of `xtask specialize qwen-model-bench`. `off` runs the plain path unchanged;
the only report difference is a new top-level `speculation_mode: "off"`.
`mtp1`/`mtp4` require `MESH_SPECIALIZE_EXECUTION=stream` (legacy and graph are
rejected before any GPU work) and BF16 KV.

- Selector: `kernels/stream_verify_check/speculation/mode.rs` (`Mode::{Off,
  Mtp(VerifyDepth)}`, `current()` with `OnceLock`). It sits outside the CUDA
  tree because the package sizes capacity from it (`prompt + output` under
  speculation, `prompt + output - 1` otherwise).
- Shared entry: `stream_forward::speculation::{load_native, recorded_stream,
  Speculator}`. `Speculator::decode(prompt, depth, output_tokens)` runs
  `Engines::prefill` then `Engines::speculate`, the same loop the
  `qwen-native-mtp-stream-spec` check runs, without the reference fork. The
  check now builds its draft, stream and engines through the same helpers.
- Bench driver: `cuda/resident_model_bench/speculation.rs`. It loads the native
  MTP draft from the same artifact on the bench context and module, builds one
  recorded stream, runs one short warmup decode (`min(output, depth + 2)` tokens),
  then one fresh prefill and speculative decode per repetition.
- Per-repetition report: `generated_token_ids` (exactly `output_tokens`; the loop
  never overshoots because `proposal_count` stops one short of the remaining
  output), `decode_total_seconds` (first round to final stream drain),
  `decode_tokens_per_second = (output_tokens - 1) / decode_total_seconds`,
  `draft_prefill_seconds` (excluded from decode, also reported in an inclusive
  rate) and `speculation {mode, depth, rounds, drafted, accepted,
  acceptance_rate, verify_argmax_chain_equal, ...}`. No `decode_intervals`: a
  round emits 1..=depth+1 tokens.
- Not compared against plain greedy here; use the check CLI for token equality.

### Bench results (2026-10-06)

256 outputs, 2 repetitions, forward and reverse order, default stack. Decode
tok/s medians; every speculative repetition had `verify_argmax_chain_equal`.

| Prompt | Plain | mtp1 (accept) | mtp4 (accept) |
|---|---|---|---|
| story-128 (106) | 62.38 | 65.08 (0.645) | 58.97 (0.297) |
| pg19-512 | 62.23 | 73.85 (0.868) | 88.86 (0.573) |

Matches the check CLI (64.9/58.6/73.6/88.2). Prefill is unchanged at ~828/1142.
NInfer d44ab584 MTP4 FP8 KV reached 150.0/195.8 on the same prompts.

### Increment 5: EOS stop (2026-10-06)

`MESH_SPECIALIZE_SPECULATION_STOP=none|eos` (absent means `none`) applies to `qwen-native-mtp-stream-spec`. With `eos`, both the reference decode and the speculative loop stop after emitting Qwen EOS 248044 or 248046. A speculative round keeps tokens up to and including the first stop token and discards the rest. The report records `speculative_discarded_after_stop`, and the cursor check accounts for those rows, because the target forward already consumed them. `qwen-model-bench` honors the same variable for timed repetitions only (close-out below).

GPU trial `spec-eos-20261006-a` (xtask `76fbb3a9`, PTX `0cd1f4ca`, 64 outputs). Evidence: `evidence/stream-eos-20261006/`.

| Prompt | Depth | Stopped | Tokens kept | Discarded | Chain equal | Cursors equal |
|---|---|---|---|---|---|---|
| eos-short (25-token chat prompt) | 1 | yes, 248046 | 2 | 1 | yes | yes |
| eos-short | 4 | yes, 248046 | 2 | 4 | yes | yes |
| story-128 | 1 | no | 64 | 0 | yes | yes |
| story-128 | 4 | no | 64 | 0 | yes | yes |

Output-length bounds were already handled (`proposal_count` caps drafts at the remaining output minus one). The first trial did not cover EOS inside the bench, EOS emitted as the pending token after prefill, or sanitizer runs. The close-out below covers all three.

#### Close-out (2026-10-06)

The bench speculation path (`resident_model_bench/speculation.rs`) reads `MESH_SPECIALIZE_SPECULATION_STOP`. Timed repetitions use it, and warmup always runs `none`. The execution JSON reports `speculation_stop`. Repetition rates use the generated token count: decode intervals are `generated - 1`, and the sequence rate divides `generated` by wall time. Without a stop, output is unchanged.

Trials ran with xtask `e5500b69` and PTX `0cd1f4ca`. Evidence: `evidence/stream-eos-20261006/`.

`eos-pending` is `eos-short` plus 26108. The pending token after prefill is therefore 248046.

`spec-eos-20261006-b` (check CLI, 16 outputs, stop `eos`):

| Prompt | Depth | Tokens | Rounds | Discarded | Chain equal |
|---|---|---|---|---|---|
| eos-pending | 1 | [248046] | 0 | 0 | yes |
| eos-pending | 4 | [248046] | 0 | 0 | yes |
| eos-short | 1 | [26108, 248046] | - | 1 | yes |
| eos-short | 4 | [26108, 248046] | - | 4 | yes |

`bench-eos-20261006-c` (`qwen-model-bench`, 16 outputs, 2 repetitions, both repetitions agree):

| Prompt | Stop | Depth | Generated | Decode intervals | Discarded |
|---|---|---|---|---|---|
| eos-pending | eos | 1, 4 | 1 | 0 (rate reported 0.0) | 0 |
| eos-short | eos | 1 | 2 | 1 | 1 |
| eos-short | eos | 4 | 2 | 1 | 4 |
| both | none | 1, 4 | 16 | 15 | 0 |

`san-eos-20261006-d` ran `eos-short` with stop `eos` and 8 outputs at depths 1 and 4, under no sanitizer, memcheck and synccheck. Every run exited 0. Memcheck and synccheck each reported `ERROR SUMMARY: 0 errors`. Tokens and the verify chain were equal, and `stopped` was true.

Whole-model racecheck exhausts host RAM, so `race-eos-20261006-e` ran it one kernel group at a time with `--kernel-name regex=`. The run covered nine groups, together covering every PTX entry that uses shared memory, at depths 1 and 4. Six groups (`attention`, `causal_attention`, the FP8 prefill/quantize group, `kv_fp8_`, `native_mtp_`, and the norm/logprob/misc group) reported `RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)` at both depths. The `fp8_a16_`, `gdn_` and `nvfp4_` groups hit the 5400 s timeout (exit 143) without a summary.

`race-eos-20261006-f` reran those three groups as eleven single-kernel regexes with 2 outputs and a 10800 s timeout. Ten reported 0 hazards at both depths: `fp8_a16_head`, `fp8_a16_simt`, `fp8_a16_small_t`, `gdn_gated_rms_norm`, `gdn_norm_gating_ninfer`, `gdn_qk_norm`, `nvfp4_a16_small_t`, `nvfp4_prefill_tiled`, `nvfp4_prefill_wide` and `nvfp4_swiglu_small_t`. `nvfp4_a4_prefill` timed out again at both depths (exit 143). Racecheck for that kernel is still not covered and needs a smaller standalone case. No run reported a hazard.
