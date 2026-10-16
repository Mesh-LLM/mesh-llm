# Decode attention v2 quality, 2026-10-16
Source: Carrack `/home/ndizazzo/dev/mesh/worktrees/tiled-default-20261016.ktW548/decode-attn-v2-quality/`.
The sibling runner and console log are copied here too. No GPU work was rerun.

Method: `qwen-model-score` with `MESH_SPECIALIZE_EXECUTION=stream` and
`MESH_SPECIALIZE_SCORE_MODE=decode`, teacher-forced M1, BF16 KV, speculation off,
capacity 40960. All preceding tokens also use M1; metrics use the final 512 targets.
Eight inputs cover 512, 2K, 8K, and approximately 32K prefixes.

Mean NLL: v1 2.611667, v2 2.603935. Mean paired Δ −0.007732540 nats/token;
paired 95% t CI [−0.021755507, +0.006290427]. Top-1 agreement on identical forced
histories is 93.9-97.1%. No greedy generation or free-running divergence was measured.
The two 32K inputs overlap. The input-level interval includes zero and does not
establish corpus generalization. The raw report's `NOT ACCEPTABLE` rule verdict
and original no-promotion statement are preserved, not rewritten as a gate pass.

Bundle provenance records `9843f3c79`; `hash-preflight.json` records hashes matching
the pins. `git diff --stat 9843f3c79 141c1c75c -- '*.rs'` returned no output, exit 0:
no Rust changes between those revisions. The intervening commit is docs/evidence only.

Decision: promoted with user approval in `41d4e0485`,
`feat(specialize): default to BF16 decode attention v2`. This is an approved
promotion despite the report's rule verdict, not a claim of token identity.
Files below 500 KB are retained; `raw-manifest.txt` lists SHA-256 and bytes for
the 16 omitted score binaries. Cleanup and task-exit receipts report success.
