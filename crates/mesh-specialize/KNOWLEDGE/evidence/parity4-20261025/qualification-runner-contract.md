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
