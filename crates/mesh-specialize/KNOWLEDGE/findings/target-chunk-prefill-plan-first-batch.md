# Target-chunk draft-prefill planner, first batch

## Assignment result

Added the pure planner at `crates/mesh-specialize/src/kernels/mtp_target_chunk_plan.rs` and independent tests in its same-basename child directory. `Plan::new(prompt_rows, target_chunk_rows, draft_chunk_rows) -> anyhow::Result<Plan>` checks prompt rows `1..=40960`, target chunk rows `1..=2048`, and draft chunk rows `5..=2048` before constructing ranges.

The plan gives each target chunk ordered non-final spans with explicit global and target-local row offsets. It also marks intersections with the globally final one-to-five prompt rows as `stage_final_rows`, never as non-final spans. A tail crossing target chunks is split into staged pieces but remains one global seed tail; `finalize_seed` is true only on the final target chunk. This planner owns no CUDA storage, stream, or lifetime behavior.

## Integration contract

For each non-final hidden row with global index `i`, the draft input token is `prompt[i + 1]`. This token is known from the prompt. Non-final spans can be only 1..=5 rows where they end at a target-chunk boundary; integration must route these through the existing small-row full-hidden path rather than assume wide-only admission.

Every `stage_final_rows` intersection must be copied into retained seed-tail storage before its target arena is overwritten. After the final target chunk returns its pending token, combine all staged tail pieces in global order and issue exactly one final native forward for the full `seed_rows` count. The shifted input for the tail also uses `prompt[i + 1]`, except the globally last row, which must use the target's final generated pending token. Do not create that pending token or read it before the final target chunk completes.

The `[2045, 2049)` regression for prompt length 2049 and target width 2048 stages rows `[2045, 2048)` from target chunk one and `[2048, 2049)` from target chunk two. Only chunk two finalizes the combined four-row seed tail.

## Status

- Planner implementation and independent tests are new; tests are prepared but **NOTRUN** because the parent owns Cargo execution.
- Target-chunk integration is **NOTRUN**.
- Borrowed norm ordering is **NOTRUN**.
- Full state, greedy, quality, sanitizer, and performance gates are **NOTRUN**.
- No CUDA implementation, interleaving claim, or speed claim is included.

## Source notes

Existing `decode.rs` runs target chunks in prompt order and exports each raw hidden chunk before the next forward overwrites its arena. Existing `initialize_draft` performs draft prefill after target prefill and builds the shifted prompt with the final target pending token. Existing `draft_prefill.rs` reserves a global 1..=5-row final tail and its native tail write finalizes the draft cache. `resident_speculation::shifted_prompt` confirms that all but its last token are `prompt[1..]`, with the pending token at the last position.

The specialized runtime knowledge index and plan exist at `crates/mesh-specialize/KNOWLEDGE/README.md` and `crates/mesh-specialize/PLAN.md`. This finding is stored beside that crate's knowledge base.

## Host-test registration and observed defect

`src/kernels.rs` registers this file under `#[cfg(test)]` so the parent can run the planner's host tests. Do not treat them as passing until the parent runs them. The current planner computes `stage_final_rows` with eager `.then_some(...)`. Rust evaluates `Span { rows: end_row - tail_first, ... }` before `then_some` checks its boolean argument. For target chunks entirely before the global seed tail, `tail_first >= end_row`, so this subtraction underflows. Leave the defect in place for the parent's red test run before the follow-up correction.

This source-only registration does not close target-chunk integration, borrowed norm ordering, or the full state, greedy, quality, sanitizer, and performance gates. All remain **NOTRUN**.

## Reproduced underflow and source fix

The parent ran `MACOSX_DEPLOYMENT_TARGET=26.0 just with-lld cargo test -p mesh-specialize --all-features mtp_target_chunk_plan::tests`. It exited 101: two tests passed, while the coverage matrix and global seed-tail tests panicked at planner line 98 when `end_row - tail_first` underflowed for chunks before the seed tail.

The source now uses lazy `bool::then(|| Span { ... })`, so the span and subtraction are evaluated only when `tail_first < end_row`. A focused `P=11, C=1, D=5` regression also checks that the first chunk has no staged tail and only the final chunk finalizes. These tests have not been rerun here. Green tests, native behavior, target-chunk interleaving, quality, safety, and speed all remain **NOTRUN** pending parent execution.
