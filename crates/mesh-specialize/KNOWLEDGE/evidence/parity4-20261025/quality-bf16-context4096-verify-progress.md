# BF16 context4096 verify scoring observation

The optimized default verify scorer completed all 49,148 targets and passed
the unchanged dispatch admission. Mean NLL is 1.4565082081821172, versus
exact control 1.4638086107718948 and pinned same-KV reference 1.4632580313730301.
The relative differences are -0.4987% and -0.4613%, respectively. Canonical
arithmetic remained inactive; this is not a canonical/shared-candidate score.

Every downloaded candidate record was checked against control for exact target
IDs, finite score fields, unique in-vocabulary ordered top probabilities and
bounded top-64 mass. Reconstructed domain NLL matches the manifest. All four
domain means improved; four targets lost more than two nats, a fraction of
0.0000813868. The JSON observation preserves score hashes and full-logit digests.

The fresh-process repeat subsequently matched all four score files byte for
byte and all full-vocabulary logit hashes exactly. Repeat dispatch admission
passed. The unchanged independent comparator passed all eight quality gates,
including VALID same-KV/window reference comparison and full-logit determinism.
The stricter +0.1% control-relative ceiling also passed.

The summary and complete comparator artifact bind those results. This closes
the BF16 context4096 verify slice only; decode-mode quality, other windows,
canonical arithmetic, device safety, performance and promotion remain open.
