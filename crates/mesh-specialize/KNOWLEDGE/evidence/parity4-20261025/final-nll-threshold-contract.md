# Final overall NLL gate

The final Rust evidence gate now requires overall candidate/control NLL at most
1.001, matching the requested 0.1% ceiling and the shell qualification comparison.
It previously retained the older 1.005 overall bound. A candidate could therefore
pass final validation while failing the requested control-relative requirement.

The owning regression uses a 0.2% control-relative increase with a worse reference
NLL, so the reference comparison cannot hide the control regression. Established
per-domain bounds, tail-loss limits, repeat hashes, and statistical arithmetic
are unchanged. No existing model result is reclassified as passing by this change.

All 23 parity-contract tests and warning-denying xtask Clippy pass locally and
natively. The completed FP8 short decode quality result already improves NLL
against control, so it also satisfies this stricter ceiling. Longer-window
quality and the full benchmark remain unfinished.
