# Quality gate for non-exact execution profiles

Status: current gate, adopted 2026-10-03. It replaces every earlier version.
Thresholds must not be loosened after seeing results. A candidate that fails
keeps its evidence and stays opt-in. Changing the gate needs a dated edit to
this file that explains the defect in the gate itself, not a failing run.
`validation/scripts/compare_scores.py` (schema version 2) implements it.

## What the gate measures

The exact profile is the control. Its integer-expanded FP8 and NVFP4 dot
products are reproduced bit for bit by an independent CPU oracle, and it keeps
those bitwise checks. Native tensor-core accumulation, online softmax, chunked
recurrence and FP8 KV change summation order and rounding. They cannot match
the control's bits, and Ninfer does not either. Ninfer's own NLL on the short
window set (1.620777, BF16 KV) is slightly lower than the control's
(1.62150638). The gate therefore measures prediction quality on real text,
not closeness to one rounding schedule.

## Corpus

- Text: `ninfer-ppl-1m-v1-slice12k`, the first 12,288 tokens (artifact
  tokenizer, no special tokens) of the Ninfer perplexity streams
  `wikitext-00`, `pg19-00`, `ninfer-00` and `zhwiki-00`, built by
  `target/specialize/reassess-20260927/make_ninfer_plans.py`.
- Short window set: context 512, stride 256, Ninfer `plan_windows` semantics
  (first window scores `[1, 512)`, later windows their last 256 targets).
  49,148 targets.
- Long window set: context 4,096 stride 2,048, and context 8,192 stride 4,096,
  on the same streams. Required for any schedule that changes behaviour past
  512 tokens: FP8 KV, split-KV or split-decode attention, chunked GDN, chunked
  prefill and prefill chunk size. Until the scorer supports these lengths the
  long rows are NOT RUN and such schedules cannot pass.
- Each scored position records the target log-probability, log-sum-exp and
  the top-64 log-probabilities.

## What gets scored

- The exact environment that would be promoted: the full stack of profile
  variables, not each schedule alone. Errors from stacked schedules compound.
- Decode-only dispatch must be scored with `MESH_SPECIALIZE_SCORE_MODE=decode`
  and the comparator's `--decode-only` flag. The run report must show the
  candidate kernels were dispatched (for example `selected_a16 > 0`); a run
  whose counters show zero candidate dispatches is invalid, not a pass.
- Full-logit hashing (`MESH_SPECIALIZE_SCORE_LOGITS_HASH=on`) on a repeated
  candidate run.

## Required rows

All must PASS. Any NOT RUN row makes the verdict INCOMPLETE.

| Row | Threshold |
| --- | --- |
| Mean NLL increase vs control, overall | at most 0.5% relative |
| Mean NLL increase vs control, each domain | at most 1.0% relative |
| Targets losing more than 2 nats of log-probability vs control | fewer than 0.1% |
| Mean NLL vs Ninfer on the same windows and KV dtype | at most 0.1% above Ninfer |
| Full-logit determinism | repeated runs give identical full-logit hashes |
| Decode-mode scoring | required for decode-only dispatch |
| Generation | no degeneration (see below) |
| Native MTP | accepted output equals ordinary greedy decode token for token |

The NLL rows apply to each required window set. The tail row is provisional:
its 2-nat and 0.1% values are not yet calibrated against Ninfer per-target
log-probabilities. The Ninfer row needs a valid comparison: scored token
counts must match per stream, and the Ninfer run must use the same KV dtype as
the candidate (BF16 KV evidence for BF16, `ppl-fp8-c512-s256` style runs for
FP8). Our intake pins a different unsloth revision than Ninfer's artifact, so
a Ninfer row failure is investigated before it is attributed to arithmetic.

## Reported, not gated

Top-1 agreement, common-partition KL (a lower bound on full KL, because
records hold only each side's top 64), the union KL estimate and
score-record repeatability. A candidate far below the control on these needs
a written explanation in its finding.

## Generation procedure

Use the matched prompts `story-128` (106 tokens) and `pg19-512` (512 tokens)
with pinned token ids, 256 greedy outputs, for control and candidate. Retain
both continuations. Divergence from the control is expected and is not a
failure. Degeneration fails: a repeated n-gram loop (any 8-gram repeated three
or more times in a row) that the control does not show, empty output, or
runaway special tokens.

## Coverage limits

Perplexity does not measure reasoning or long answers. A small checkable task
set remains a follow-up before a default change is called serving-equivalent.
