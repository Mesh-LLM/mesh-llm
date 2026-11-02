# Qualification admission and remaining proof

Status: INCOMPLETE. The launcher has 406 required rows. A bounded selection
retains the complete inventory and cannot produce a full qualification pass.
The inventory includes 224 boundaries, eight EOS cases, 20 failures, 22 operator
checks, 66 operator sanitizer runs, 12 affected-stack sanitizer runs, eight
generation continuations, four interleaved-session checks, and 42 scoring or
comparison rows. The six added operators cover canonical FP8 projections,
residual-add, NVFP4, GDN convolution, and BF16/FP8 attention. Their normal and
eighteen sanitizer checks were absent from the original 382-row inventory.
Historical indexes retain that earlier inventory; no pass is added retroactively.

## Exact arithmetic control

`exact-control-env.json` pins the source-reviewed per-KV control. Each arm has
68 selectors. The runner supplies the KV dtype and full-logit hashing itself.
It rejects any changed, unknown, added, or missing control selector. Current
defaults must not be mistaken for the original arithmetic control.

The control uses integer-expanded projections, original normalization and
SiLU, serial GDN recurrence, and FP64 attention. FP8 storage remains lossy.
Its exact attention route encodes and decodes persistent FP8 KV through BF16
scratch. This means exact arithmetic over the selected KV representation,
not equality to BF16 KV storage.

The relevant dispatch owners are `stream_forward/ops.rs:445-510`,
`stream_forward/layers.rs:120-318`, `stream_forward/functions.rs:462-579`,
`fp8_decode_schedule.rs:65-82`, `nvfp4_profile.rs:45-72`, and
`kv_dtype.rs:175-209`, relative to `src/kernels/cuda` for stream modules and
`src/kernels` for selector modules.

The control scores decode mode for both KV types. Exact FP8 verify is not
currently admitted by `stream_forward/verify_logits.rs:44-51`, which requires
direct FP8 attention. Direct FP8 requires split-decode rather than exact FP64
attention. `compare_scores.py:148-156` explicitly permits a decode control
against a verify candidate with the same window and forward-row protocol.
This supported comparison does not imply exact FP8 verify exists.

## Candidate application and quality

`CANDIDATE_SELECTORS=/absolute/path/selectors.json` supplies one JSON object.
The only admitted key is `MESH_SPECIALIZE_ATTENTION_PREFILL_SLICED`, with the
string value `on` or `off`. For example:

```json
{"MESH_SPECIALIZE_ATTENTION_PREFILL_SLICED":"on"}
```

Absent input or `{}` preserves the existing binary defaults. Unknown keys,
runner-owned selectors such as KV dtype or execution mode, nonstring values,
unknown values, malformed JSON, and multiple JSON documents fail precheck.
The runner copies and validates the input before acquiring the GPU lock or
observing services. It records the original bytes in
`candidate-selectors.input.json`, the sorted resolved explicit overrides in
`candidate-selectors.json`, and their source path and input SHA-256 in
`candidate-selector-provenance.json`. These artifacts are included in
`inputs.sha256`. Unspecified selectors remain binary defaults identified by the
hashed executable; the runner does not claim to resolve those defaults itself.
The launch array is readonly, so later source-file changes cannot alter it.

The runner still clears all inherited `MESH_SPECIALIZE_*` values. It applies
the frozen overrides as command-local environment assignments to operators,
operator sanitizers, interleaving, boundaries, EOS/failure cases, stack
sanitizers (including family coverage runs), quality `on`/`repeat` and decode
candidate arms, and generation `on`. Every such assignment is preserved in
the launch's `.command` artifact. Candidate overrides are never exported into
the shared runner environment, exact-control arms, or comparison processes.
`environment.txt` remains the sanitized common environment, not the candidate
launch environment. Legacy per-family racecheck reuse identifies only a bundle,
not its selectors, so any nonempty explicit candidate disables that reuse.

`inputs.sha256` also includes the consumed short-EOS manifest and prompt,
the selected racecheck family lists, and `racecheck-family-coverage.json` when
stack sanitizers are selected. These hashes record provenance; they do not
establish that old family coverage includes a newly selected kernel. A new
attention candidate still needs independently reviewed family coverage and
actual dispatch evidence before safety certification.

Run `bash qualification-selector-contract-tests.sh` with Bash 4 or newer and
GNU `timeout`, `jq`, and `sha256sum` on PATH. It runs CPU process/environment
fixtures through the real command logger and actual quality/generation command
builders, verifies frozen selection and control isolation, rejects invalid
inputs, and checks the 406-row count. It is not device qualification.

`BOUNDARY_TARGET_ARITHMETIC=on` explicitly selects the default-off canonical
target for real head-boundary, edge/failure, and affected-stack sanitizer
commands. Absent or `off`
retains the deployed target. The launched command is recorded with the selected
environment, and the case execution report exposes actual canonical enqueues.
Quality controls/candidates do not inherit this choice. A boundary result under
this setting certifies that named candidate, not the unchanged default stack.

Each KV/window requires exact decode control, candidate verify and repeat,
verify comparison, candidate decode and repeat, and decode comparison with
`--decode-only`. Verify scoring alone cannot certify decode-only dispatch.
Both comparisons retain the existing quality gates and additionally require
overall control-relative NLL increase no greater than 0.001.

`score-dispatch.jq` checks control environment equality, selected arithmetic,
inactive candidate counters, and real FP8 codec application. Candidate reports
must have nonzero applicable prefill, decode, head, GDN, verify epilogue, and
FP8 direct/grouped/v2 counters. Resolved function names alone do not suffice.
The retained fixture projects actual counters and full-logit hashes from the
completed FP8 verify 49,148-target run. It tests admission behavior only.

`run-exact-control-smoke.sh` launches actual control scoring over 17-token
prefixes in four domains. It tests selectors and dispatch for both KV types.
It is not a full-corpus quality or long-context qualification.

## Current-config stack racecheck admission

New ordinary-default partitions use only explicit retained-native admission:
FRESH_RACECHECK_REQUEST_{BF16_OFF,BF16_AUTO,FP8_OFF,FP8_AUTO} and corresponding
FRESH_RACECHECK_REQUEST_SHA256_* are required for every selected partition.
The caller supplies canonical absolute requests and externally reviewed digests;
legacy reuse and sidecar/family-list inputs may not mix with the selected path.
Preflight checks strict request/config/case/policy, immutable raw collection,
current X/PTX/model/prompt/tools and product build receipts before GPU observation.
The request is copied into OUT; consumed input refs and frozen bytes enter the
startup checksum manifest. Default family lists are not consumed for this path.
After the existing GPU lock/snapshots, fresh GPU XML must match parsed
UUID/architecture/driver/CUDA. Dispatch calls fresh_admission.py, never family
commands or legacy fallbacks. CPU replay runs now; native collection did not.
Rows label evidence_origin:precollected-native and execution_in_this_run:false;
admission_exit_code is the actual validator status (null if not executed), while
exit_code additionally reflects runner binding/postcheck failure. Original native
statuses remain hash refs; no family status0 is fabricated. Command/GPU/request
identities are retained and rechecked after replay.
All 406 row IDs, other native obligations, explicit four-OFF controls and v2 full
launch coverage remain unchanged. This is not automatic review or full406 PASS.
Every staged overlay must include fresh_racecheck.sh beside run-qualification.sh;
missing helper fails sourcing, with no conditional fallback.

Legacy partitions without the ordinary-default expectation resolve their family
list with this precedence:
`RACECHECK_FAMILIES_BF16_OFF`, `RACECHECK_FAMILIES_BF16_AUTO`,
`RACECHECK_FAMILIES_FP8_OFF`, or `RACECHECK_FAMILIES_FP8_AUTO` for that
partition, then the global `RACECHECK_FAMILIES`, then the existing per-KV
bundled default. Empty values fall through. At startup the runner freezes the
selected path and records its SHA-256 in `inputs.sha256` for each selected
racecheck partition. It rejects a changed file before using it. Partial
non-racecheck selections do not consult family paths. A list still needs
independent current trace/SASS review, and zero instrumentation is not admitted.

Each legacy stack racecheck row requires three absolute caller-supplied paths:
`RACECHECK_CONFIG_BF16_AUTO`, `RACECHECK_MANIFEST_BF16_AUTO`, and
`RACECHECK_RECEIPTS_BF16_AUTO`, with corresponding BF16_OFF, FP8_AUTO, or
FP8_OFF suffixes. Schemas are in `racecheck-validation/README.md`. Supply
absolute tool paths in `RACECHECK_PROFILER`, `RACECHECK_DISASSEMBLER`, and
`RACECHECK_REPLAY`; the sanitizer remains `COMPUTE_SANITIZER`. Tool binaries
are hashed; version strings remain reviewed metadata, not probed versions.

After family execution, admission compares executable, PTX, model, prompt,
frozen explicit selectors, case/environment, and tool hashes to the config.
A selected-row `nvidia-smi -i 0 -q -x` probe binds GPU UUID,
product_architecture, driver_version, and cuda_version; missing fields fail.
Family tags/windows and per-symbol instrumented counts must match the runner
index. Report, race log, race command, coverage command, and raw dump hashes
must match actual retained current-run artifacts. Coverage process failure
fails its family; raw dumps are retained rather than deleted.

The unchanged checker runs into a fresh exclusive output. Its union proof and
native replay must succeed, and bound inputs must remain unchanged.
`coverage-binding.json` binds config, manifest, receipts, checker, case,
selectors, GPU identity, family index, inputs/tools, and family artifacts.
`admission.json` hashes the binding and fresh `coverage-validation.json`.
Missing proof fails the stack row. Existing admission/binding/validation
outputs, including dangling symlinks, are refused before probing. Saved PASS
JSON cannot qualify. Partial non-stack selections do not consult these inputs
or run these probes. The 406 inventory IDs and numerical gates are unchanged.

Approved authentic identical reuse remains possible. It additionally requires
original `$tag.command`, `$tag.coverage.command`, and `$tag.dump`, copied with
the report/log/counts and checked against the config-bound sidecar. Missing
original artifacts cause a fresh family run, never fabricated transcripts.
Existing explicit-candidate legacy-reuse restrictions remain.

The caller must collect and independently review current trace/SASS inventories,
raw dumps, receipts, and command artifacts. Old launch windows and nonempty
families do not prove a union. The runner does not invent sidecars, authenticate
their provenance, or collect new profiler traces. Keep referenced files immutable
and available for replay. Local fixtures mock only GPU identity: matching
bindings reach the real checker and deliberately fail on synthetic evidence.
They are not native coverage acceptance.

## Observed full-depth rejection

An otherwise passing inventory cannot qualify without at least one observed
full-depth rejection among successful ordinary non-EOS boundary rows. This
adds no inventory IDs and does not require every case to reject.

`boundary_cases()` records the exact one-element case path and SHA-256 with
each row's report path and SHA-256. `aggregate()` calls
`rejection_witnesses()` after its existing report rehash checks. Each candidate
must be a unique required, selected boundary ID with `passed=true` and process
exit 0. Its case fields must encode that same inventory ID. Aggregation
rehashes both files, replays the unchanged ordinary boundary predicate, and
runs `bash rejection-validation/check.sh REPORT EXPECTED_SINGLE_CASE_JSON`.
The checker is itself included in `inputs.sha256`.

The resulting `rejection-witnesses.jsonl` and `qualification.json` preserve
validated report/case paths and hashes. `observed_rejection` is true only when
at least one checker invocation succeeds. Both `complete` and `all_passed`
require this witness in addition to every existing gate. Missing, all-accepted,
tail-only, failed-process, and mutated evidence cannot supply the witness.
`finish()` turns an otherwise zero exit into failure when qualification is
incomplete, including when no witness exists.

Any nonempty `ROW_IDS` selection reports `partial_selection=true`, explains
that witnesses cover selected rows only in `rejection_limitation`, and cannot
produce full qualification. It may report a validated selected-row witness;
that is not evidence for unrun rows. The reducer tests use synthetic round and
cursor fixtures to test these rules, not to claim native rejection execution.

## Reducer and native jq correction

Five native failure commands in the first bounded qualification run exited
zero with passing real receipts, but the shell predicate returned false under
Carrack's jq 1.8.2. The identical extracted predicate returned true locally.
The site expression had an `as` binding inside a boolean chain. Moving that
binding ahead of the chain makes the receipt context explicit. All five
retained native failure receipts now pass replay. Original indexes are retained.

The aggregator requires the literal nonempty inventory and rehashes passing
reports. Empty inventories, duplicates, missing reports, tampered evidence,
nonzero process exits, unknown controls, missing hashes, and zero candidate
application counters have deterministic rejection tests.
Every indexed row must also name a required inventory ID. Extra unknown rows,
noninteger exits, malformed fields, and a passing row with a nonzero exit or
invalid digest invalidate the whole inventory rather than being silently ignored.
Fixed-output boundary rows additionally require the entire requested output
budget under both head policies, no early stop, and no discarded outputs.
Equal but truncated ordinary/speculative vectors cannot satisfy that gate.

Safety admission requires the tool's own completed summary. Racecheck must
report zero hazards, errors, and warnings; a generic zero-error line alone is
insufficient. Any nonzero error/hazard/warning summary rejects the report even
if another line says zero errors. The deterministic tests cover missing and
contradictory summaries. The parser also replays successfully against retained
real memcheck, synccheck, and racecheck logs. This tightens evidence admission
without changing operator cases or claiming any new device execution.

The actual original-arithmetic control smoke passed for both KV types. Each
scored 64 targets across four 17-token prefixes, selected 14,912 baseline FP8
projections and zero A16 projections. FP8 additionally recorded 2,048 encodes
and 2,048 decodes; BF16 recorded neither. Both reported exact FP64 attention.
This proves control reachability, not full-corpus quality.

The eight-case BF16 eager fresh batch passed six cases and failed both 2047-row
depth variants at ordinary/speculative output index 14. Run and Skip generated
identical speculative IDs in all eight cases. The batch exit remains 1.

A bounded prefill-normalization operator racecheck completed with zero hazards,
errors, or warnings. It does not close affected-stack racecheck. The smaller
real model-stack retry again ended with SSH exit 255 and a header-only log,
despite keepalives. No completion summary exists and its cause is unresolved.

The pinned story-128 and pg19-512 generation control/candidate runs completed
for BF16 and FP8, all eight with 256 outputs and no novel repeated 8-gram
loop, empty output, or runaway special-token failure. Reports confirm exact
control profiles and zero candidate dispatch, and positive candidate A16,
fused residual, GDN, and head counts. This is generation evidence, not NLL
or native MTP identity. The bounded index correctly leaves 374 rows unrun.

The four BF16/FP8 by eager/graph interleaving rows passed actual isolated versus
alternating session comparisons, including full hidden/logit bytes and active
state. See `interleaving-checkpoint.md` for actual capture/update/replay counters.

Full boundary execution, complete same-KV/window reference scoring, and
affected-stack racecheck
remain required. Source admission and reducer tests do not close those rows.
