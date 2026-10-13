# W77 original evidence

`run.tar.gz` preserves the ten revision-identity pairs and their cleanup receipts,
frozen inputs, build logs, exact runner/checker sources and fixture transcripts.
It also retains both clean pinned graph synccheck runs and the original w76
exit-11 logs. See [QA.md](QA.md) for the scenario-to-artifact map and
[the finding](../../findings/w77-fp8kv-identity-20261013.md) for qualification limits.

Verify the archive before extracting it into a new directory:

```bash
shasum -a 256 -c run.tar.gz.sha256
mkdir /absolute/new-evidence-copy
tar -xzf run.tar.gz -C /absolute/new-evidence-copy
```

The archive excludes the model, binaries, PTX, and source tar files. Exact hashes,
revisions, and original paths are in `source-provenance.txt` and
`w77/manifest.json`. Original artifacts remain under
`/home/ndizazzo/dev/mesh/worktrees/w77-identity-20261013.59Ofd9` on Carrack.
The embedded manifest uses those absolute paths. Rechecking it requires the
original hash-matching files, and checker commands rewrite verdict files.
Use a separate copy for any replay; don't alter the retained original evidence.

`checker-B1.tar.gz` is a separate, later correction record. The original checker
allowed extra role metadata to override case requirements. The corrected checker
rejects those mismatches; six CLI regressions went from red to green, all 23
checker tests passed, and the corrected final check passed the same ten original
pairs on a fresh copy at 10:50:15 EDT. No inference or service pause was needed.
The delta contains the corrected checker, regression tests, logs, replay script,
receipt, and replay verdict. Both archives have independent `.sha256` sidecars.
The original archive and original result bytes are unchanged.

This is token-identity evidence, not a performance, quality, memory, or NInfer
parity result. The original w76 sanitizer failure is non-reproduced, not explained.
