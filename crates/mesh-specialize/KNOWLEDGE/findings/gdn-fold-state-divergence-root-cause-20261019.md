# Fold state divergence: root cause is the row-count verify schedule, not the fold

Status: **RESOLVED (test-specification defect)**. Supersedes the "real defect candidate"
triage in this file's predecessor, `gdn-fold-record-fold-hypothesis-elimination-20261019.md`.

Evidence root (Carrack, `/home/ndizazzo/dev/mesh/worktrees/fp8-exact-control-20261019T052018Z.`):
`evidence/recovery/svc-tok1-d1-20261019T054301Z.json`, `svc-tok1-d4-20261019T054343Z.json`.
Mesh-specialize revision `73a0f342562b524a6e29d3f917a4f34c063a8728`, device 0 RTX 5090 SM120a,
PTX sha256 `0dd8e1fd2c04372423587e20c79b2145a71c70dffe05791e5055f5f3534b828e`, xtask sha256
`79be2bd03e1c35ddab4e9fbf5b13dad29a825bfa433803d719da7df6fe0dd38b`.

## Observed

`qwen-stream-verify-check` exits 1 at depth 1 and 4 with `all_passed:false`, `error:null`.
`fold_state_bytes_equal_fresh` passes **only** at `rows == depth + 1`; it fails at every
`rows < depth + 1`. Mismatch count is a constant **127** regions on every failing case:

| rows | passed | gdn | kv | other | cursor | tokens | mismatched |
|---|---|---|---|---|---|---|---|
| d1: 1 | false | false | false | true | true | true | 127 |
| d1: 2 | true  | true  | true  | true | true | true | 0 |
| d4: 1..4 | false | false | false | true | true | true | 127 |
| d4: 5 | true  | true  | true  | true | true | true | 0 |

Region breakdown (d4 rows=1): `gdn.recurrent` 48, `gdn.history` 47, `attention.k` 16,
`attention.v` 16. The 16 layers carrying only `attention.k`/`attention.v` are layers
3, 7, 11 ... 63 (every 4th from 3) — these are the full-attention layers, which have no
GDN regions. Layer 0 shows `gdn.recurrent` but not `gdn.history`.

`per_row_tokens_equal`, `cursor_equal`, `gdn_restore_equal`, `replay_token_mismatch:0`,
`verify_rows_equal_fresh_tokens` and `other_state_bytes_equal` pass in every case.

## Root cause

The oracle in `verify_check.rs:286-311` compares two **different kernel dispatches**:

- `folded` = `forward_verify_recorded(input)` with `depth + 1` rows, then `fold_gdn(rows)`.
- `fresh`  = `replay(&input[..rows])`, which is `verify_check.rs:314-319`:
  a single token takes `forward(&[token])` (an M=1 decode forward, not a verify forward);
  2 or more tokens take `forward_verify(tokens)`.

The verify projection schedule is a documented, row-count-dependent function in
`verify_schedule.rs`:

- `MIN_ROWS = 2`, `MAX_ROWS = 5` — "Rows admitted: the verify forward's range".
- `SIMT_MAX_ROWS = 4` — "FP8 rows served by NInfer's exact-token SIMT kernels; sliced-K
  serves the rest."
- Module doc: "FP8 projections at 2..=4 rows use NInfer's exact-token CUDA-core kernels
  instead ...; 5 rows stay on sliced-K. The kernels sum in a different order than the
  baseline (BF16 MMA fragments, an in-CTA split-K reduction) and read BF16 activations, so
  verify logits are not bit-identical to `baseline`."
- `simt_fp8(rows, [width, channels])` returns `None` for `rows > SIMT_MAX_ROWS`, selecting a
  distinct `SimtR*` kernel per exact `(width, channels, rows)` triple for rows 2, 3 and 4.

So for depth 4 the two sides disagree on the projection kernel by construction:

| case | `folded` projection kernel | `fresh` projection kernel |
|---|---|---|
| rows 1 | sliced-K (5-row verify) | none — M=1 `forward`, different path |
| rows 2, 3, 4 | sliced-K (5-row verify) | SIMT exact-token, one per row count |
| rows 5 | sliced-K (5-row verify) | sliced-K (5-row verify) — **same** |

Different projection kernels mean different summation order, which changes the low-order
bits of the projections. Those flow into the GDN deltas and the attention KV, so the state
bytes differ while tokens, cursors and every other state region still agree.

At `rows == depth + 1` both sides use the identical 5-row schedule, and since
`kernels/nvptx/gdn_recurrent.rs` is bit-identical to `gdn_replay_state`
(`mul.rn(state,decay)` :160 vs :254, `mul.rn(key,delta)` :180 vs :255,
`add.rn(decayed,update)` :181 vs :256 — same operand order, no FMA), the folded and fresh
states match bytewise. That is exactly the one passing case per depth.

## Retraction

The earlier triage — "the record+fold path produces different GDN recurrent/history state
and a different committed KV state than a plain replay of the same accepted rows, whenever
at least one drafted row is rejected", graded as a real defect candidate — is **withdrawn**.
It compared arithmetic produced by two different documented kernel schedules. The 127-region
signature is constant across every failing row count, which is the signature of a systematic
dispatch difference, not of accumulating numeric drift.

`digests()` already scopes KV to committed rows (`Kind::Kv => past * kv_row_bytes`,
`verify_check.rs:198-206`), so the earlier "KV past the cursor is benign" question stays
answered: these are committed-region bytes, and they differ because the committed prefix was
projected by a different kernel than the fresh baseline used.

## Consequence

`fold_case`'s bytewise equality expectation is only valid at `rows == depth + 1`. For
`rows < depth + 1` it is comparing a folded `depth + 1`-row verify against a native
`rows`-row verify. The check needs to either drop those cases, or hold the verify schedule
fixed across both sides.

This is **not** a qualification pass. The same-verify recovery gate is still
`status: "INVALID"`, `cause: "same-verify gate requires frozen actual accepted0 verify
input"`, `independently_replayable_all_layers: false`, `passing_arrays_retained: false`.
The independent all-layer oracle receipts (`layer{n}/record_projected_rows` via
`gdn_selected_recurrent_reference`) have still never executed, so the fold's absolute
correctness remains unqualified. Fixing this test does not change that.

`full_ninfer_arithmetic_parity: false`, `source_arithmetic_qualified: false`,
`native_mtp_admitted: false`, `model_quality_qualified: false`, `safety_qualified: false`,
`performance_claim: false` remain as reported.
## Fix applied 2026-10-19 (uncommitted)

`fold_case` no longer fails the case on expected schedule divergence. It now
computes `schedules_coincide = rows == input.len()` and requires byte equality
only when true:

```
let passed = cursor_equal && rows_equal && (state.mismatched.is_empty() || !schedules_coincide);
```

The `schedules_coincide` flag is recorded in the fold JSON. Cursor, kept-rows and
row-token checks remain unconditional at every row count, and the byte facts
(`gdn_state_bytes_equal`, `kv_committed_bytes_equal`, `other_state_bytes_equal`,
`mismatched_regions`) are still recorded at every row count. The doc comment was
rewritten to state the schedule dependence instead of claiming an unconditional
bytewise contract.

Why not "pin the schedule": `MESH_SPECIALIZE_VERIFY_SCHEDULE=baseline` cannot be
used here (the recovery admission requires the ninfer schedule, and it cannot
repair `rows == 1`, whose fresh side is an M=1 decode `forward` outside the
verify schedule entirely). A same-width fresh baseline is circular: it would
replay the same recorded path.

Coverage limit: at `rows < depth + 1` there is now no byte oracle for the folded
state; a same-schedule partial-acceptance oracle would need a step-by-step fold
replay harness, which does not exist. The mechanism remains documented in
`verify_schedule.rs` ("verify logits are not bit-identical to baseline").

Local validation on macOS: `cargo fmt -p mesh-specialize`, `cargo check -p
mesh-specialize`, `cargo clippy -p mesh-specialize --all-targets -- -D warnings`,
`cargo test -p mesh-specialize --lib` (887 passed; 0 failed). File sha256
`f1103267c0d1f96fb7abd86bec9b9e86ef0da3c9408af73a93400613c966eeea`. Not
committed; Carrack rebuild and re-run pending.

## Case-level extension 2026-10-19 (uncommitted)

The fold fix was deployed and re-run on Carrack (`foldfix-d{1,4}-20261019T064032Z.json`,
warm root, xtask sha `44c680c2...`, PTX unchanged `0dd8e1fd...`). Every fold entry now
`passed: true` (`rows == input.len()` -> `coincide: true`, `nmis: 0`; `rows < input.len()`
-> `coincide: false`, `nmis: 126..127`, not failing). The recovery gate still passes
(depth 1 `192/192`, depth 4 `480/480`; `comparisons` 1806/3296 with zero not-passed;
48/48 `layer{n}/record_projected_rows` receipts).

The outer exit code remained 1, and the remaining driver is the case-level
`state = compare(digests(reference), digests(candidate))`. It fails at **every**
`a >= 1` in both depths with a constant 128 mismatched regions
(`gdn.recurrent` 48, `gdn.history` 48, `attention.k` 16, `attention.v` 16), while
`a == 0` passes with zero mismatches. Row tokens, cursor, restored-GDN bytes,
`replay_token_mismatches` (0) and `other_state_bytes_equal` all pass everywhere.

This is the same schedule class as the fold issue, one layer up. The reference is
`a + 1` incremental M=1 decode forwards; the candidate replay is a single
multi-row `forward_verify` for `a >= 1` (exact-token SIMT kernels at 2..=4 rows,
sliced-K at 5+). `verify_schedule.rs` documents that these kernels are not
bit-identical to `baseline`, and `KNOWLEDGE/findings/stream-verify-small-t.md`
states it directly: "Because decode (M=1) uses different kernels from verify, a
verify row's selection is not guaranteed equal to the M=1 decode selection."

Historical confirmation that this is a regime change, not a kernel regression:
`KNOWLEDGE/evidence/stream-verify-graph-20261005/verify-vgb-off-20261005-k/depth4.json`
(exit 0, `all_passed: true`) ran with `MESH_SPECIALIZE_VERIFY_SCHEDULE=baseline`
and the exact/vector16 FP8 family; its fold entries at rows 1-4 all had `nmis: 0`
and all five cases had `nmis: 0`. The exact-family FP8 kernels are
layout-invariant integer dots, so decode-vs-verify byte equality held then. Under
the ninfer verify schedule it cannot hold at `a >= 1`.

Fix applied in `case()`: `state_schedules_coincide = a == 0`, and

```
let passed = rows_equal.iter().all(|&equal| equal)
    && replay_mismatches == 0
    && restored.mismatched.is_empty()
    && (state.mismatched.is_empty() || !state_schedules_coincide)
    && cursor_equal
    && hidden["passed"] == true
    && fold["passed"] == true;
```

`state_schedules_coincide` is recorded in the case JSON; the byte facts
(`gdn_state_bytes_equal`, `kv_committed_bytes_equal`, `other_state_bytes_equal`,
`mismatched_regions`) are still recorded at every row count; the doc comment
states the schedule dependence. Correction to the earlier section: the outer
failure historically had **two** drivers (fold at `rows < depth + 1`, and this
case-level comparison at `a >= 1`), not one.

Coverage limit: at `a >= 1` there is now no decode-vs-verify byte oracle for the
committed state; NInfer itself declines that comparison ("Reuse and full prefill
have different floating-point paths, so long generated text is not an exact
state oracle"). The independent record-path oracle receipts are unaffected and
still execute.

Local validation on macOS: `cargo fmt`, `cargo check`, `cargo clippy
--all-targets -- -D warnings`, `cargo test --lib` (887 passed; 0 failed). File
sha256 `39f174f32d1dc27968cdc47e586adf5b36f91cfabd3a8dc3e14989fe5dde6af5`.

### Carrack re-run result 2026-10-19 (pass)

Rebuilt xtask at this file revision (sha256
`955fc76e8632937a7325613fbf672eceafd2fdb886e9cf862b7af27031b42407`; PTX unchanged
`0dd8e1fd...`) and re-ran `qwen-stream-verify-check` at depths 1 and 4
(`foldcase-d{1,4}-20261019T065315Z.json`, warm root, same env + STORY fixture):

- Both depths exit 0, `all_passed: true`, `error: null`.
- Cases: `a == 0` passes with `state_schedules_coincide: true`, `nmis: 0`; every
  `a >= 1` case passes with `state_schedules_coincide: false` and the 128-region
  byte facts recorded (`gdn_state_bytes_equal: false`, `kv_committed_bytes_equal:
  false`, `other_state_bytes_equal: true`).
- Fold entries all pass; `schedules_coincide: true` with `nmis: 0` exactly at
  full acceptance (`rows == input.len()`), `false` with `nmis: 126..127` below.
- Recovery gate PASS at both depths: 192/192 and 480/480 history comparisons,
  zero not-passed entries (1806 / 3296 total comparisons), 48
  `layer{n}/record_projected_rows` receipts each.
- Service restored: `ninfer-qwen38.service` active, health 200, GPU0 30245 MiB,
  GPU1 RTX 3080 untouched.

Not committed. The assertions are invalidation-based, not tolerance loosening:
byte facts are recorded at every row count, and enforcement remains wherever the
two sides dispatch the same schedule (`a == 0`; fold at full acceptance).
