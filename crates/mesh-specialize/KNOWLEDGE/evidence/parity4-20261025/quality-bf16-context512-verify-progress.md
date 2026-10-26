# BF16 context512 verify scoring observation

The optimized default verify scorer completed 49,148 targets with mean NLL
1.613965828358325, versus exact control 1.6214176456943856. The control-relative
difference is -0.4596%; each of the four domain means also decreased. Seven
targets lost more than two nats, a fraction of 0.000142427. Every recorded target
ID matches the control, and the parent checked every candidate record's finite
log probability/logsumexp, unique in-vocabulary ordered top IDs and bounded
top-64 probability mass. Reconstructed domain NLL matches the manifest.

The unchanged dispatch predicate passed. Actual counters include 626,688 paired
FP8 verify launches, 705,024 FP8 W8S2 selections, 548,352 fused NVFP4 down-v2
dispatches and 78,336 fused FP8 SwiGLU dispatches. Canonical arithmetic remained
disabled. These observations establish real default-stack verify application,
not application of the newer canonical or diagnostic candidates.

The fresh-process repeat subsequently completed with identical bytes in all four
score files and identical full-vocabulary logit hashes. The unchanged independent
comparator passed all eight gates, and the additional control-relative +0.1%
ceiling passed. NLL is 0.4076% below the pinned same-KV reference; all protocol
window/count checks were VALID. The comparison JSON and summary bind the actual
manifests, score hashes, comparator and corpus.

This closes only the BF16 context512 verify slice. Decode-mode quality and other
windows remain pending. The scorer's `model_quality_passed` field stays null
because comparison is an independent step. No canonical arithmetic, performance
or promotion claim follows from this bounded quality pass.
