# Full-chunk vector FC experiment

`MESH_SPECIALIZE_MTP_Q8_FC_PREFILL=vector-2048` selects the vector-staged FC
only for an exact 2,048-row draft chunk. Every smaller extent retains ordinary
C4/C8. The independent KV selector is unchanged. The default remains `window`;
the existing explicit legacy paired-wide switch still overrides both selectors.

The actual seven-group operator comparison against current C8 measured cost
0.3906 at 2,048 rows, but 9.35 at six rows. The restricted selector avoids
extrapolating a crossover from resource counts or obsolete R64 timing. Five exact
dyadic operator shapes passed, which does not establish arbitrary model cache
identity: MMA arithmetic differs from C8. Treat this as a CHANGED experiment.

Model application, accepted-ID/state checks, independent quality, strict
sanitizers, and paired full-request timing remain unrun. No candidate is promoted.
The exhaustive selector test checks every admitted row count and independent
KV selection so short-shape regressions cannot hide behind a large-chunk win.

The first native bundle passed 58 canonical tests, both Clippy checks, supported
release build, all 925 source checks, and ten focused selector tests. That bundle
does not yet prove model application. A model-owned successful-wide-FC enqueue
counter is now reported separately from the requested schedule. It includes
warmup and excludes graph replays. Its revised compiler gates and immutable
bundle build must pass before the GPU model experiment uses the counter.

The standalone FC checker now honors the existing explicit diagnostic safety
scope by omitting event loops while retaining all five shapes, exact controls,
guards, and repeated outputs. This allows focused sanitizer runs without
benchmarking instrumented kernels. Full scope remains the default; the report
states whether safety timing was disabled. Its compiler gates and device
sanitizer runs remain pending.
