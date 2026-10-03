# Quality gates for non-exact execution profiles

Status: policy fixed on 2026-09-27, before any fast-profile scoring result
existed. The internal gate was replaced on 2026-10-02; see the dated section
below. Thresholds below must not be loosened after seeing results. A change
that fails keeps its evidence and stays opt-in; a new gate needs a new dated
entry that explains why the old one was wrong, without citing the failing run
as the reason.

## Why bit identity is not the only gate

The exact profile already quantizes activations: FP8 projections use per-row
FP8 codes and scales, and NVFP4 projections use packed E2M1 groups with FP8
scales. "Exact" means the integer-expanded dot products and reconstruction are
reproduced bit for bit by an independent CPU oracle. Native tensor-core
floating-point accumulation, online softmax and chunked recurrence change
summation order and intermediate rounding. They cannot reproduce those bits,
and neither does Ninfer. The exact profile stays as the control and keeps all
of its existing bitwise checks.

## Corpus and protocol

- Text: `ninfer-ppl-1m-v1-slice12k`, the first 12,288 tokens (artifact
  tokenizer, no special tokens) of the Ninfer perplexity corpus streams
  `wikitext-00`, `pg19-00`, `ninfer-00` and `zhwiki-00`. Built by
  `target/specialize/reassess-20260927/make_ninfer_plans.py`; token counts in
  `ppl-slice/token-counts.json`.
- Windows: context 512, stride 256 (Ninfer `plan_windows` semantics: the first
  window scores `[1, 512)`, later windows score only their last 256 targets).
  Once chunked prefill exists, the same gates repeat at context 4,096 and
  stride 2,048.
- Every scored position records the target log-probability, top-1 token and
  the top-64 log-probabilities of both profiles' full-vocabulary softmax.
- KL uses the exact profile as P. Clarified 2026-09-28, before any scoring run
  existed: records hold only each profile's own top 64, so a union id absent
  from one list has no known probability there. The gated KL is therefore
  computed on a common partition: every id present in both top-64 lists is its
  own cell, and one bucket holds all other ids, with each profile's bucket mass
  equal to one minus its mass on the shared ids. By the data-processing
  inequality this is a lower bound on the full-vocabulary KL. The comparator
  also reports an estimate that assigns absent union ids
  `min(p64, tail/(n+1))`; that estimate is informational, not gated.

## Superseded internal gate (2026-09-27 to 2026-10-02)

Replaced by the October 2 gate below. Kept for the record; prior scoring runs
were judged against it.

All must hold, overall and per domain unless stated.

| Metric | Threshold |
| --- | --- |
| Mean NLL increase, overall | at most 0.5% relative |
| Mean NLL increase, each domain | at most 1.0% relative |
| Top-1 agreement over all scored positions | at least 98.0% |
| Mean KL(exact ‖ fast) | at most 0.02 nats |
| 99.9th-percentile KL | at most 1.0 nat |
| Same-profile determinism | identical inputs give identical logits |

These are project screening thresholds, not literature-backed universal
tolerances. The earlier justification about typical FP8/NVFP4 quality damage
was unsupported and is withdrawn; the numeric thresholds are unchanged.
A lower NLL than the control passes the NLL rows but not the distribution rows.

## Gate as of 2026-10-02: quality anchored to targets, not to one rounding schedule

### Why the September 27 gate was wrong

The project goal is Ninfer-level throughput at Ninfer-level quality. The old
gate measured something else: closeness to our own FP64-exact control.

- This file already states that native tensor-core accumulation, online
  softmax and chunked recurrence cannot reproduce the exact bits, and that
  Ninfer does not either. The top-1 and KL rows still required near-identity
  with that one schedule. A profile using Ninfer's own arithmetic could fail
  them while predicting the text as well or better.
- Ninfer's own perplexity tool, on the same windows with BF16 KV, scored mean
  NLL 1.620777 against our exact control's 1.62150638. The reference we are
  trying to match predicts held-out text slightly better than the control the
  old gate treated as ground truth. Nothing in that comparison involves a fast
  candidate of ours.
- Top-1 agreement counts every argmax flip equally. Near-tie positions flip
  under any change in summation order, with no change in how well the model
  predicts the actual next token.
- The gated KL was a common-partition lower bound (September 28 limits), so
  its fixed 0.02 nat ceiling was never a measured property of full logits.

Disclosure: this rewrite was requested on 2026-10-02 after earlier opt-in
candidates had been scored against the old gate. Those results are not the
reason above, and none of them is grandfathered. Every candidate, including
earlier ones, must be rescored against all rows below before promotion.

### Required rows

Same corpus, windows and records as above. P is the exact control on the same
artifact. All rows hold overall and for each of the four domains.

| Metric | Threshold |
| --- | --- |
| Mean NLL increase against the exact control | at most 0.5% overall, 1.0% per domain |
| Per-target log-probability drop | fewer than 0.1% of scored targets lose more than 2 nats against the control |
| Same-profile determinism | identical inputs give identical full logits (full-logit hash, not top-64 records) |
| Generation | no degeneration absent from the control on the matched prompts |

The NLL row is unchanged. The log-probability-drop row replaces the
distribution rows as the damage detector: it fails a candidate that wrecks
specific predictions even when the mean hides it, and it is measured on the
real next token, so near-tie argmax flips do not count against it. Thresholds
are fixed screening choices made before any run is scored against them; they
must not be loosened after seeing results.

### Reported, not gated

- Top-1 agreement and common-partition KL (mean and 99.9th percentile)
  against the exact control, overall and per domain.
- Candidate NLL against Ninfer's NLL on the same windows and KV type, with the
  confounds listed in the next section.

A candidate whose reported top-1 or KL is far worse than other passing
candidates gets a written explanation in its finding before promotion.

## External comparison: Ninfer on the same text

Ninfer scores the same slice with `ninfer-perplexity` at matched context,
stride and KV type. Its artifact hash matches the published unsloth-based conversion manifest.
Our intake pins a different unsloth revision, and canonical logical tensor
equality is unresolved. Runtime, embedding precision, and potentially source
weight differences confound this external comparison. It is reported, not used as a
pass/fail gate for arithmetic, alongside the exact control's gap to Ninfer.
Scored token counts must match per stream, or the tokenization differs and the
comparison is invalid.

## Generation checks

Generated continuations of the matched prompts are retained for both
profiles. Greedy divergence alone is neither a failure nor a pass. Output that
degenerates (for example repeated n-gram loops absent from the control) fails
regardless of the metrics above.

## Coverage limits

Perplexity and teacher-forced agreement do not measure reasoning or long
answers. A small checkable task set remains a follow-up before any default
change is described as quality-equivalent for serving.

## Measurement limits identified on September 28

Top-64 records cannot prove the full-logit determinism gate or full-vocabulary
KL. Byte-identical repeated score records establish only score-record
repeatability. The comparator leaves full-logit determinism NOT RUN, so these
records alone cannot produce an overall PASS or justify profile promotion.
The common-partition KL is explicitly a lower bound, not an estimate of the
unobserved tail; a small lower bound does not prove a small full KL. The
thresholds remain unchanged. No arithmetic candidate was promoted.
