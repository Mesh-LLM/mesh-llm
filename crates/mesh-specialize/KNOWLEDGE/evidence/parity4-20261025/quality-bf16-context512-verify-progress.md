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

Fresh-process repeat scoring is active. Full-logit and score-record repeatability,
the independent complete comparator, decode-mode quality and other windows are
still pending. The scorer's `model_quality_passed` field is null. No complete
quality pass, promotion or performance claim is made from mean NLL alone.
