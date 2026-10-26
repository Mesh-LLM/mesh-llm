# BF16 context4096 exact scoring control

The deferred quality batch completed the exact BF16 context4096/stride2048
decode control with all 49,148 required targets. Mean NLL is
1.4638086107718948; the same-KV pinned reference is 1.4632580313730301,
a relative difference of 0.0003762695. The unchanged frozen-selector/corpus
dispatch predicate passed. Canonical arithmetic is inactive, and the scorer
reports null `model_quality_passed` because independent candidate comparison
is not part of scoring success.

The parent downloaded all four score files and checked every record: exact
corpus/window target IDs, finite log probability/logsumexp, unique in-vocabulary
top IDs, ordered nonpositive probabilities, bounded top-64 mass and reconstructed
domain NLL. Every raw score hash and full-vocabulary logit digest is retained in
the JSON observation. Overall NLL reconstructs within floating summation noise.

The reference report has the same context, stride, corpus, KV dtype and scored
target count. Its internal prefill chunk is 1024 while our forward-row protocol
is 512; these are retained implementation facts, not proof of identical arithmetic
or timing. The established quality comparator must still validate window bounds,
counts, candidate quality and full-logit/record repeatability.

Candidate verify scoring is active in the existing batch. Candidate/repeat,
decode/repeat and both full comparisons remain pending. This completed baseline
does not qualify candidate quality, canonical arithmetic, device safety, other
windows, performance or promotion.
