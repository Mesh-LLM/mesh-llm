# Current selector regression checkpoint

The integrated native CPU suites passed after the shared-SwiGLU model selector,
full-chunk-only vector FC selector, actual FC enqueue counter, and sampling oracle
ownership repair. `just with-lld cargo test -p mesh-specialize --lib` passed
1,813 tests; `just with-lld cargo test -p xtask` passed 193. Both exited zero.
All 927 source checksum checks passed across the run.

Each suite reports one ignored subprocess entry fixture. The owning parent tests
explicitly launch those fixtures to exercise fatal completion cleanup and producer
failure behavior. No product test or numerical gate was skipped or weakened.
The exact commands, counts, source-manifest digest, and log digests are bound in
`native-current-selectors-regression.json`.

This run covers the actual integrated native Rust CPU paths only. It does not
establish GPU model execution, complete sanitizer coverage, final arithmetic
quality, or matched performance parity. Existing workspace manifest warnings and
the mold probe fallback remain separate from these passing test results.
