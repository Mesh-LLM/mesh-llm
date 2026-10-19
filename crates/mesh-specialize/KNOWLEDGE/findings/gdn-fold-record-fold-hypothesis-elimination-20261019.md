# GDN fold divergence: two competing hypotheses eliminated by source

Status: **SUPERSEDED** by `gdn-fold-state-divergence-root-cause-20261019.md`. The root
cause is the row-count-dependent verify projection schedule (`verify_schedule.rs`,
`SIMT_MAX_ROWS = 4`; rows 2..=4 use SIMT exact-token kernels, 5 rows use sliced-K), which
makes the `fold_case` oracle compare two different kernel dispatches whenever
`rows < depth + 1`. The "real defect candidate" triage below is **withdrawn**. Both
hypothesis eliminations below remain valid and are not re-derived by the successor.

## Observed symptom

`qwen-stream-verify-check` (`tools/xtask/src/specialize.rs:64`) fails at depth 1
and depth 4, exit 1, `all_passed: false` with `error: null`. Per-case
`fold_state_bytes_equal_fresh` diverges, while `per_row_tokens_equal`,
`cursor_equal`, `gdn_restore_equal`, `replay_token_mismatch`,
`verify_rows_equal_fresh_tokens` and `other_state_bytes_equal` all pass.

Mismatched regions: `layers.NN.gdn.recurrent`, `layers.NN.gdn.history`, plus
`attention.k` / `attention.v` on every 4th layer (03, 07, 11 … 63).

Recorded characterisation: the fold case passes iff zero drafted rows are
rejected (`rows == depth + 1`) and fails whenever `>= 1` row is rejected.
**This characterisation is inherited from the pre-2026-10-19 run and should be
re-verified against the preserved JSON before it is relied on further.**

## Hypothesis 1 — the fold re-derives gates (NInfer's documented failure mode): DEAD

NInfer's design doc (`docs/maintainer/replayssm-gdn.md:396-397`) records that
folds which recompute gates from a different computation path produce
normal-looking output while recurrent state drifts. That suggested mesh-specialize
re-derives gates at fold time, because `gdn_record.rs:466-471` launches the fold
replay with `.ptrs(&[a.k, a.decay, a.delta, recurrent])` and no gates pointer.

Reading the kernels settles it. Every replay/fold kernel takes
`(k, decay, delta, state)` and consumes **stored** decay and **stored** delta:

- `kernels/nvptx/gdn_replay.rs:213` `gdn_replay_state`
- `kernels/nvptx/gdn_replay.rs:294` `gdn_replay_state_fma`
- `kernels/nvptx/gdn_replay.rs:525` `gdn_fold_batched`
- `kernels/nvptx/gdn_replay.rs:543` `gdn_fold_batched_fma`

None reads `g` or `beta` from upstream tensors. `a.decay` is a byte copy of
`g.gates[2]` (`gdn_record.rs:427`, `:436`), and `a.delta` is the recorded update.
`beta` is consumed only inside the *record* kernel, where `delta` is formed
(`gdn_replay.rs:162` `mul.rn(prediction_delta, beta_value)`) and then stored.
So the replay already satisfies NInfer's "store the gate, do not recompute" rule.

**Conclusion: gate re-derivation is not the defect.**

## Hypothesis 2 — FMA / separate-mul-add pairing is wrong: DEAD

`gdn_replay.rs:282-289` carries a hard constraint: the FMA fold
("must not be paired with `gdn_recurrent_record` deltas") exists because FMA
applies single rounding where the live path applies two. A wrong pairing would
produce exactly this bitwise divergence.

Source says the pairing is correct by construction:

- `gdn_record.rs:45-48` binds `RECORD_KERNEL`/`REPLAY_KERNEL` together and
  `FUSED_RECORD_KERNEL`/`FUSED_REPLAY_KERNEL` together, resolved as one struct.
- `gdn_record.rs:328` `mode()` returns `Mode::Fused` only when the fused handles
  exist **and** the live recurrence is `gdn_recurrent_ninfer`; otherwise
  `Mode::Scratch`. Record and fold always take their pair from the same `mode`
  (`gdn_record.rs:472-475`, `gdn_record/fold.rs:212-214`).
- `layers.rs:92-94` computes `live_ninfer`, and `layers.rs:225` then dispatches
  `launch_fused` for `Mode::Fused` or the plain `gdn_recurrent_ninfer` handle for
  `Mode::Scratch`/`None`.

Decisively, the production non-fused recurrence `kernels/nvptx/gdn_recurrent.rs`
is arithmetically **bit-identical** to the non-fused fold replay:

| step | `gdn_recurrent.rs` | `gdn_replay_state` |
|---|---|---|
| decay | `mul.rn(state, decay)` (:160) | `mul.rn(current_state, decay)` (:254) |
| update | `mul.rn(key, delta)` (:180) | `mul.rn(key, delta)` (:255) |
| combine | `add.rn(decayed, update)` (:181) | `add.rn(decayed, update)` (:256) |

Same operand order, same rounding sequence, no FMA. So in `Scratch` mode the
record-then-fold path is bit-exact against the live path by construction, and in
`Fused` mode `gdn_recurrent_ninfer_record` pairs with `gdn_replay_state_fma`.

**Conclusion: arithmetic pairing is not the defect either.**

## What this leaves

Arithmetic analysis says the fold should reproduce the live path bit-for-bit at
*every* row count. Yet the partial-row cases diverge. That contradiction is the
most informative fact recorded here: it points at **what the fold replays for a
partial row set** — the recorded `k` / `decay` / `delta` / `qkv` selection, the
`rows` plumbing through `plan_fold` / `enqueue_fold`, or the history rebuild in
`gdn_replay.rs:481-503` — rather than at instruction-level rounding.

Note also that the two symptoms are not obviously one defect. `fold_layer`
(`gdn_record.rs:465`, `:484-492`) writes only recurrent and history; it writes no
attention K/V region at all. The committed `attention.k` / `attention.v`
mismatches therefore cannot originate in the fold and need a separate
explanation.

## Limitations

Source reading only. Nothing was built, run or re-measured for this entry, and no
GPU was touched. The row-count characterisation above is inherited and unverified
against the preserved report JSON. Tree revision under test was not confirmed on
the Carrack snapshot (no `.git` at that path). `native_mtp_admitted: false` and
`full_ninfer_arithmetic_parity: false`, so no NInfer agreement can clear this.

## Next step

Re-verify the "passes iff zero rejected rows" characterisation directly against
the preserved `evidence/recovery/svc-tok1-d{1,4}-*.json`, then instrument the
partial-row fold (recorded operands actually replayed vs the fresh verify's)
rather than its arithmetic.