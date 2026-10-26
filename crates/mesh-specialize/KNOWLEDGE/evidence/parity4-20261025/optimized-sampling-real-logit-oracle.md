# Optimized sampling on actual model logits

The committed exact top-k partition path passed the independent insertion-based
probability oracle on 64 actual model rows. Four requests covered BF16/FP8 and
seeds 42/99, with 16 output rows per request and all 248,320 vocabulary entries
compared each time. Every reported support mismatch and absolute probability
error was zero. Outputs differed between seeds within each KV format.

The experiment used temperature 0.8, top-k 20, top-p 0.9, min-p 0.05, and both
presence/frequency penalties 0.1. It exercised actual ordinary model logits and
sequence history rather than a synthetic replacement. The complete command
exited zero, and parent read every oracle row. The JSON receipt binds all four
raw reports, per-row full-logit hashes, executable/PTX, and launch script.

This result checks the optimized ordinary filtering/probability implementation.
It does not establish speculative draw-schedule parity, complete stochastic
quality/safety, throughput gain, or final NInfer sampling/runtime parity.
