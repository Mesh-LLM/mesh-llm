# Final reference and model pins

The Rust final-engine gate now requires NInfer revision
`2c94555b8a74c3feff25df8a50b767c22961e559` and model SHA-256
`74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82`.
Previously it required only nonempty source revisions and matching model hashes
across sides. A complete result for a different reference or model could have
qualified the wrong task, especially when invoked without the shell wrapper.

The regression changes both engine model hashes to the same wrong digest and
separately changes only the reference revision. Both fail final admission.
Evidence-only diagnostics retain their existing scope. No measured result,
quality threshold, statistical arithmetic, or runtime behavior changes.

All 43 parity-contract tests, xtask check, and warning-denying Clippy pass
locally and natively. Workspace formatting and diff whitespace checks pass.
Actual reference raw-token execution and final
performance qualification remain incomplete.
