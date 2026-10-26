# BF16 context4096 decode score observation

The optimized default BF16 context4096/stride2048 decode scorer completed all
49,148 targets and passed frozen dispatch admission. Mean NLL is
1.4565563689027394, versus exact control 1.4638086107718948 and same-KV
pinned reference 1.4632580313730301. Those are relative improvements of
0.4954% and 0.4580%. Canonical arithmetic remained inactive.

The parent downloaded and checked every score record: target IDs match the
control exactly, score fields and top probabilities are finite, top IDs are
unique and in vocabulary, probabilities are ordered/nonpositive, top-64 mass
is bounded, and reconstructed domain NLL matches the manifest. All four domain
means improved. Four targets lost more than two nats, a fraction of
0.0000813868. Raw score hashes and full-vocabulary logit digests are retained
in the JSON observation.

Fresh-process repeatability and the independent full comparison remain pending.
The earlier verify pass does not substitute for decode evidence. No complete
decode quality, other-window, canonical, safety, performance or promotion claim
is made from this observation.
