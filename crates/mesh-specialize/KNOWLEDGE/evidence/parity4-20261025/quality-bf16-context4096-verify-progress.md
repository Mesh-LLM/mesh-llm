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

The fresh-process repeat is active, and full quality adjudication remains
pending. Scorer success alone does not qualify repeatability, all quality gates,
decode-mode behavior, other windows, device safety, performance or promotion.
