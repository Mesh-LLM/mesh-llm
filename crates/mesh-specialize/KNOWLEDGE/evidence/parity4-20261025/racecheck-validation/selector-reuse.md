# Selector-bound racecheck precollection

Nonempty candidate selectors may reuse only a newly captured proof set with
schema `racecheck-selector-reuse-v1`. Legacy `.done` and bundle-only receipts
remain eligible only for the existing empty-selector path. Neither a JSON
status declaration nor this validator can establish historical process truth.
The collector must retain the original process-status files and invocations;
the parent must review their provenance before supplying a reuse root.

Any nonnull config `ordinary_verify_policy_expectation` is explicitly rejected
before selector admission, including when selectors are `{}`. Absent or null
keeps the existing legacy contract; this is not a new-policy reuse exception.
Fresh ordinary-default sidecars require the generic checker's exact policy marker
and application counters, while runner/postcollection integration remains pending.

`reuse.json` contains exactly `schema`, `config`, `manifest`, `receipts`, and
`families`. The middle three are hashed artifact references to the existing
generic checker documents. Each family contains exactly `tag`, `race_status`,
`coverage_status`, `environment`, and `review`; the last four are hashed file
references. Status files must be original decimal zero, not reconstructed from
an old marker or report. Environment is JSON containing the exact current
effective CUDA/stream/KV/graph/canonical settings and candidate selectors.
Review is a nonempty retained independent review of original commands, raw
dump transcription, trace inventory and architecture-specific shared-memory
classification. A hash binds review bytes, not the truth of that review.

The validator checks all current model/PTX/executable/prompt and tool hashes,
case, selectors, graph/KV, GPU/driver/CUDA identity and exact family windows.
It parses original commands and raw launch dumps, checks original status
artifacts and copied bytes, then invokes the unchanged generic coverage
checker and native replay. The runner validates the proof before copying,
checks each copied artifact hash, runs existing coverage admission and validates
the proof again. Device observations may have different volatile XML fields,
but their stable identity must match; mutation within one admission rejects.
Checker and validator source hashes are rechecked during admission.

The proof set must also supply the existing reuse-layout files
`out-TAG/case-0000.json`, `TAG.log`, `TAG.command`,
`TAG.coverage.command`, `TAG.dump`, and `TAG.coverage`. Every file must match
the separately bound original family artifacts. This format does not permit
inventing missing status files, environment, review or raw dumps for legacy
runs. Missing native state sidecars or a failed replay rejects the proof.

Parent CPU validation passed explicit Python compilation, the nearest16-test
reuse/checker suite with two existing real-integration tests skipped for absent
live inputs, shell syntax, source-aware ShellCheck and the full qualification
script contracts. Fake replay fixtures test admission only. No native
selector-bound reuse or racecheck family union has been accepted yet.

Linux tests were subsequently run with `RACECHECK_TEST_REPLAY` set to the
authentic repaired replay executable. All16 tests pass with only the full
positive native coverage integration skipped, because current trace/SASS and
family sidecars have not been collected. The real executable rejects incomplete
state evidence as expected. The full shell fixture also exercises successful
reuse through the actual validator, copy checks and generic coverage admission,
then corrupts a copied receipt and confirms rejection. Its fake device identity
and fake positive replay are explicitly synthetic, not native qualification.
Parent corrected the fixture's local-variable/subshell scope without lint
suppression. Full-severity source-aware ShellCheck, syntax and the complete
qualification shell suite now pass, including both copy-path scenarios.
Final retained shell evidence is
`/tmp/ulw-ninfer-resume-20261102.lvBlne/qualification-selector-reuse-v4/script-tests.WkMHE2`.
