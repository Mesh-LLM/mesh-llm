# Shared-token rejected launch guards

The actual hardware diagnostic invoked all five shared-down and all five
shared-SwiGLU entry capacities with zero active rows and capacity-plus-one active
rows. All 20 invalid launches returned without modifying any guarded input,
weight, scale, residual, output, or inactive buffer bytes. Parent checked every
observation in `shared-token-rejected-launches.json` against its raw report.

The raw report SHA-256 is
`21df793a1b83625760c28ce41856f8d875fff7ee98dfdff7f448bc59e68134f0`,
and the actual PTX SHA-256 is
`ae29ce507e1bd93a8af0f0680482a3928b5147c0a5f160e07f621ca9a277811d`.
The command was `xtask specialize nvfp4-shared-token-guards-check --ptx PATH
--device 0 --output NEW_FILE` using the immutable shared-token-guards bundle.

This diagnostic checks explicit invalid active-count rejection only. It does not
substitute for valid-prefix operator tests, compute-sanitizer, model state/token
identity, or performance qualification. The earlier reboot-interrupted attempt
remains retained; the completed result comes from the fresh restart2 evidence root.
